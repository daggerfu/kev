#!/usr/bin/env python3
"""Reference: turn a pretrained bidirectional encoder into a decision model.

This file is the encoder-side counterpart to decoder_decision.py.
It shows two practical modes for BERT/ModernBERT-style models:

MODE A — Packed sequence with a block-diagonal/segment attention mask
    One input contains state + all options + a decision marker.
    The attention mask is 2D/4D and prevents option tokens from attending to
    other options. This keeps options isolated while still allowing a single
    encoder pass.

MODE B — Cross-encoder pairs
    Score each option independently:
        [CLS] state + question [SEP] option_k [SEP]
    Run the encoder K times (or batch K rows) and apply a small scorer to the
    pooled representation. This is simple, robust, and easy to calibrate, but
    costs more compute for large K.

The script uses a tiny random BERT config for --dry-run (no downloads).
A real ModernBERT/BERT model can be loaded with --model, which may download.

Examples:
    python3 encoder_decision.py --dry-run
    python3 encoder_decision.py --dry-run --mode pairs
    python3 encoder_decision.py --model answerdotai/ModernBERT-base --dry-run-real-tokenizer

Shape walkthrough (mode A, packed):
    input_ids:      [B, L]
    attention_mask: [B, L]          1=real token, 0=padding
    block_mask:     [B, L, L]       1=may attend, 0=must not attend
    option_spans:   [B, K, 2]       (start, end) token indices per option
    decide_pos:     [B]             position of [DECIDE] marker

    hidden = encoder(input_ids, attention_mask=block_mask)[0]   # [B, L, H]
    option_states = pool(hidden, option_spans)                  # [B, K, H]
    decide_state  = hidden[arange(B), decide_pos]               # [B, H]
    logits = PointerHead(option_states, decide_state)            # [B, K]
    probs  = softmax(logits)                                     # [B, K]

The key encoder-specific invariant: bidirectional attention means every token can
see every other token unless you mask it. So isolation is YOUR responsibility.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

try:
    from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel
except Exception as exc:  # pragma: no cover
    AutoModel = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    BertConfig = None  # type: ignore[assignment]
    BertModel = None  # type: ignore[assignment]
    _TRANSFORMERS_IMPORT_ERROR = exc
else:
    _TRANSFORMERS_IMPORT_ERROR = None

try:
    from peft import LoraConfig, TaskType, get_peft_model
except Exception:  # pragma: no cover
    LoraConfig = None  # type: ignore[assignment]
    TaskType = None  # type: ignore[assignment]
    get_peft_model = None  # type: ignore[assignment]


# --- Data model ---------------------------------------------------------------

@dataclass
class DecisionExample:
    state: str
    question: str
    options: Dict[str, str]
    answer: str


@dataclass
class PackedBatch:
    input_ids: "torch.Tensor"      # [B, L]
    attention_mask: "torch.Tensor" # [B, L] padding mask
    block_mask: "torch.Tensor"     # [B, 1, L, L] or [B, L, L] attention allow mask
    option_spans: "torch.Tensor"   # [B, K, 2] start/end inclusive, -1 for pad
    decide_pos: "torch.Tensor"     # [B]
    labels: "torch.Tensor"         # [B]
    option_keys: List[List[str]]


@dataclass
class PairBatch:
    input_ids: "torch.Tensor"      # [B*K, L]
    attention_mask: "torch.Tensor" # [B*K, L]
    option_index: "torch.Tensor"   # [B*K] which option this row is
    example_index: "torch.Tensor"  # [B*K] which example this row belongs to
    labels: "torch.Tensor"         # [B] correct option index per example
    num_options: List[int]


# --- Simple tokenizer for dry-run ---------------------------------------------

CLS = "[CLS]"
SEP = "[SEP]"
PAD = "[PAD]"
UNK = "[UNK]"
DECIDE = "[DECIDE]"
OPT = "[OPT]"  # marks start of an option span in packed mode


class SimpleTokenizer:
    def __init__(self) -> None:
        self.special = [PAD, UNK, CLS, SEP, DECIDE, OPT]
        self.vocab: Dict[str, int] = {t: i for i, t in enumerate(self.special)}
        self.inv = {i: t for t, i in self.vocab.items()}
        self.pad_token_id = self.vocab[PAD]
        self.unk_token_id = self.vocab[UNK]
        self.cls_token_id = self.vocab[CLS]
        self.sep_token_id = self.vocab[SEP]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def add_tokens(self, tokens: Sequence[str]) -> None:
        for tok in tokens:
            if tok not in self.vocab:
                i = len(self.vocab)
                self.vocab[tok] = i
                self.inv[i] = tok

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        for tok in [CLS, SEP, DECIDE, OPT]:
            text = text.replace(tok, f" {tok} ")
        ids: List[int] = []
        for piece in text.strip().split():
            if not piece:
                continue
            if piece not in self.vocab:
                self.add_tokens([piece])
            ids.append(self.vocab.get(piece, self.unk_token_id))
        if add_special_tokens:
            ids = [self.cls_token_id] + ids + [self.sep_token_id]
        return ids

    def __call__(self, text: str, add_special_tokens: bool = False, **_: object) -> Dict[str, List[int]]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def sanitize(text: str) -> str:
    for tok in [CLS, SEP, DECIDE, OPT, PAD, UNK]:
        text = text.replace(tok, " ")
    return text


# --- Mode A: packed sequence --------------------------------------------------

def build_packed_record(example: DecisionExample, tokenizer, *, max_length: int = 256) -> Dict[str, object]:
    """Pack state + question + all options into one encoder input.

    Layout:
        [CLS] state question [SEP] [OPT] opt1 tokens [SEP] [OPT] opt2 tokens [SEP] ... [DECIDE]

    We assign a block id to every token:
        block 0 = prefix ([CLS], state, question, first [SEP]) and [DECIDE]
        block k = option k tokens including its [OPT] and [SEP]

    The block attention mask allows:
        - prefix tokens <-> prefix tokens
        - option k tokens <-> prefix tokens
        - option k tokens <-> option k tokens
        - decide token <-> prefix tokens
        - NO option k <-> option j when k != j

    This is the encoder equivalent of "isolation". Without it, a bidirectional
    encoder would let option A read option B, which makes probabilities depend on
    which other options are present in the same packed input.
    """
    state = sanitize(example.state)
    question = sanitize(example.question)
    prefix_text = f"{state} {question}"
    prefix_ids = [tokenizer.cls_token_id] + tokenizer(prefix_text, add_special_tokens=False)["input_ids"] + [tokenizer.sep_token_id]
    input_ids: List[int] = list(prefix_ids)
    # Block 0 for prefix.
    block_ids: List[int] = [0] * len(input_ids)

    option_spans: List[Tuple[int, int]] = []
    option_keys: List[str] = []
    for k, (key, desc) in enumerate(example.options.items(), start=1):
        key_s = sanitize(str(key))
        desc_s = sanitize(str(desc))
        opt_text = f"{OPT} {key_s} {desc_s}"
        opt_ids = tokenizer(opt_text, add_special_tokens=False)["input_ids"] + [tokenizer.sep_token_id]
        start = len(input_ids)
        input_ids.extend(opt_ids)
        end = len(input_ids) - 1  # inclusive span end (points to [SEP] of option)
        option_spans.append((start, end))
        option_keys.append(str(key))
        block_ids.extend([k] * len(opt_ids))

    decide_ids = tokenizer(DECIDE, add_special_tokens=False)["input_ids"]
    decide_pos = len(input_ids)
    input_ids.extend(decide_ids)
    block_ids.extend([0] * len(decide_ids))  # decide belongs to prefix/global block

    if len(input_ids) > max_length:
        raise ValueError(f"Packed input too long: {len(input_ids)} > {max_length}")
    if example.answer not in example.options:
        raise ValueError(f"Answer {example.answer!r} not in options")
    label = option_keys.index(str(example.answer))

    return {
        "input_ids": input_ids,
        "block_ids": block_ids,
        "option_spans": option_spans,
        "decide_pos": decide_pos,
        "label": label,
        "option_keys": option_keys,
    }


def make_block_attention_mask(block_ids: List[int]) -> "torch.Tensor":
    """Build [L, L] mask where 1 means allowed attention.

    This is stricter than a normal BERT mask. Normal BERT allows every token to
    attend to every non-padding token. Here we additionally forbid cross-option
    attention.

    Rule:
      allow(i, j) iff block_i == 0 or block_j == 0 or block_i == block_j

    So prefix (0) is global context; option blocks are isolated from each other.
    """
    b = torch.tensor(block_ids)
    # [L,1] == [1,L] gives pairwise equality.
    same = b[:, None] == b[None, :]
    prefix_i = b[:, None] == 0
    prefix_j = b[None, :] == 0
    allow = same | prefix_i | prefix_j
    return allow.to(torch.long)


def collate_packed(records: List[Dict[str, object]], pad_token_id: int) -> PackedBatch:
    B = len(records)
    Lmax = max(len(r["input_ids"]) for r in records)  # type: ignore[arg-type]
    Kmax = max(len(r["option_spans"]) for r in records)  # type: ignore[arg-type]

    input_ids = torch.full((B, Lmax), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((B, Lmax), dtype=torch.long)
    block_mask = torch.zeros((B, Lmax, Lmax), dtype=torch.long)
    option_spans = torch.full((B, Kmax, 2), -1, dtype=torch.long)
    decide_pos = torch.zeros((B,), dtype=torch.long)
    labels = torch.zeros((B,), dtype=torch.long)
    option_keys: List[List[str]] = []

    for i, r in enumerate(records):
        ids = r["input_ids"]  # type: ignore[assignment]
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :L] = 1
        bm = make_block_attention_mask(r["block_ids"])  # type: ignore[arg-type]
        # Also forbid attention to padding positions.
        block_mask[i, :L, :L] = bm
        spans = r["option_spans"]  # type: ignore[assignment]
        for k, (s, e) in enumerate(spans):
            option_spans[i, k, 0] = s
            option_spans[i, k, 1] = e
        decide_pos[i] = int(r["decide_pos"])  # type: ignore[arg-type]
        labels[i] = int(r["label"])  # type: ignore[arg-type]
        option_keys.append(list(r["option_keys"]))  # type: ignore[arg-type]

    # Expand to [B, 1, L, L] if you want to pass as additive/extended mask.
    # Here we keep [B, L, L] and convert in the model.
    return PackedBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        block_mask=block_mask,
        option_spans=option_spans,
        decide_pos=decide_pos,
        labels=labels,
        option_keys=option_keys,
    )


# --- Mode B: cross-encoder pairs ---------------------------------------------

def build_pair_rows(example: DecisionExample, tokenizer, *, max_length: int = 256) -> List[Dict[str, object]]:
    """Build one input row per option.

    Layout:
        [CLS] state question [SEP] option_key option_desc [SEP]

    This is the easiest correct baseline. Each option is scored independently, so
    there is no cross-option leakage by construction. The cost is K encoder passes
    per question (or K rows in a batch).
    """
    state = sanitize(example.state)
    question = sanitize(example.question)
    rows = []
    keys = list(example.options.keys())
    for k, (key, desc) in enumerate(example.options.items()):
        left = f"{state} {question}"
        right = f"{sanitize(str(key))} {sanitize(str(desc))}"
        # Manual [CLS] left [SEP] right [SEP] to keep dry-run tokenizer simple.
        ids = (
            [tokenizer.cls_token_id]
            + tokenizer(left, add_special_tokens=False)["input_ids"]
            + [tokenizer.sep_token_id]
            + tokenizer(right, add_special_tokens=False)["input_ids"]
            + [tokenizer.sep_token_id]
        )
        if len(ids) > max_length:
            ids = ids[:max_length]
        rows.append({"input_ids": ids, "option_index": k, "label": keys.index(example.answer), "num_options": len(keys)})
    return rows


def collate_pairs(rows: List[Dict[str, object]], pad_token_id: int) -> PairBatch:
    Bk = len(rows)
    Lmax = max(len(r["input_ids"]) for r in rows)  # type: ignore[arg-type]
    input_ids = torch.full((Bk, Lmax), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((Bk, Lmax), dtype=torch.long)
    option_index = torch.zeros((Bk,), dtype=torch.long)
    example_index = torch.zeros((Bk,), dtype=torch.long)
    # Infer example boundaries from contiguous option_index reset not needed here;
    # caller passes rows grouped by example and we reconstruct labels per example.
    # For simplicity this reference assumes rows are for one batch of examples in order.
    labels_by_example: List[int] = []
    num_options: List[int] = []
    current_example = -1
    seen = -1
    for i, r in enumerate(rows):
        ids = r["input_ids"]  # type: ignore[assignment]
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :L] = 1
        oi = int(r["option_index"])  # type: ignore[arg-type]
        option_index[i] = oi
        if oi == 0:
            current_example += 1
            labels_by_example.append(int(r["label"]))  # type: ignore[arg-type]
            num_options.append(int(r["num_options"]))  # type: ignore[arg-type]
        example_index[i] = current_example
    labels = torch.tensor(labels_by_example, dtype=torch.long)
    return PairBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        option_index=option_index,
        example_index=example_index,
        labels=labels,
        num_options=num_options,
    )
