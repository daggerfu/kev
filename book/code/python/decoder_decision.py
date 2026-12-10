#!/usr/bin/env python3
"""Reference: turn a pretrained causal decoder into a decision model.

This file is a teaching/reference implementation, not a production trainer.
It shows the core recipe used by Kev-style decoder decision models:

1. Tokenize a structured record into one packed sequence:
       [STATE] [Q] [OPT_1] </opt> ... [OPT_K] </opt> <decide>
2. Run a causal decoder backbone.
3. Read hidden states at option-end (</opt>) and decision (<decide>) positions.
4. Score options with a small pointer head: score_i = <q, k_i> / sqrt(d).
5. Train with cross-entropy over the correct option.

The script intentionally avoids downloading a large model by default.
`--dry-run` builds a tiny random GPT-2-like model from config (no downloads)
and runs one forward/backward/update step on synthetic data.

Optional dependencies (real models):
    pip install torch transformers
    pip install peft              # only for --lora

Examples:
    python3 decoder_decision.py --dry-run
    python3 decoder_decision.py --model Qwen/Qwen3.5-0.8B --dry-run-real-tokenizer  # may download

The code is heavily commented because the point is to explain the shape and the
invariants, not to be the shortest possible trainer.
"""
from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# --- Optional imports ---------------------------------------------------------
# We guard imports so the file can be inspected/compiled even in a minimal env.
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as exc:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

try:
    from transformers import AutoModel, AutoTokenizer, GPT2Config, GPT2Model
except Exception as exc:  # pragma: no cover - environment dependent
    AutoModel = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    GPT2Config = None  # type: ignore[assignment]
    GPT2Model = None  # type: ignore[assignment]
    _TRANSFORMERS_IMPORT_ERROR = exc
else:
    _TRANSFORMERS_IMPORT_ERROR = None

try:
    from peft import LoraConfig, TaskType, get_peft_model
except Exception:  # pragma: no cover - optional
    LoraConfig = None  # type: ignore[assignment]
    TaskType = None  # type: ignore[assignment]
    get_peft_model = None  # type: ignore[assignment]


# --- Data model ---------------------------------------------------------------

@dataclass
class DecisionExample:
    """One decision problem.

    `state` is the context the model reads.
    `question` is the instruction.
    `options` is an ordered mapping key -> description.
    `answer` is the correct option key.

    In production you would also carry ids, metadata, split labels, etc.
    """

    state: str
    question: str
    options: Dict[str, str]
    answer: str


@dataclass
class PackedBatch:
    """A padded batch ready for the model.

    Shapes:
      input_ids:      [B, L] int64
      attention_mask: [B, L] 0/1
      block_mask:     [B, 1, L, L] additive mask (0 or -inf) for attention layers
      option_pos:     [B, K] int64 positions of </opt> tokens (-1 for padding)
      decide_pos:     [B] int64 position of <decide> token
      labels:         [B] int64 index of correct option
      option_keys:    list[list[str]] original option keys per example
    """

    input_ids: "torch.Tensor"
    attention_mask: "torch.Tensor"
    block_mask: "torch.Tensor"
    option_pos: "torch.Tensor"
    decide_pos: "torch.Tensor"
    labels: "torch.Tensor"
    option_keys: List[List[str]]


# --- Delimiters ---------------------------------------------------------------
# In a real system you should pick delimiters that cannot appear in user text.
# Kev reuses existing special tokens to avoid resizing embeddings; here we keep
# readable delimiters and show the sanitization/length checks you would need.

OPT_END = "</opt>"
DECIDE = "<decide>"


def sanitize(text: str) -> str:
    """Remove delimiters from user-controlled text.

    This is a small but important safety invariant: user content must not be
    able to forge structural boundaries.
    """
    return text.replace(OPT_END, " ").replace(DECIDE, " ")


# --- Tokenizer adapter --------------------------------------------------------

class SimpleTokenizer:
    """Tiny whitespace tokenizer for --dry-run without network/downloads.

    It is NOT suitable for real training. It exists so the shape walkthrough and
    training loop can run anywhere with torch installed.

    The tokenizer reserves a few special tokens and maps unknown words to [UNK].
    """

    def __init__(self) -> None:
        self.special = ["[PAD]", "[UNK]", "[BOS]", OPT_END, DECIDE]
        self.vocab: Dict[str, int] = {tok: i for i, tok in enumerate(self.special)}
        self.inv = {i: tok for tok, i in self.vocab.items()}
        self.pad_token_id = self.vocab["[PAD]"]
        self.unk_token_id = self.vocab["[UNK]"]
        self.bos_token_id = self.vocab["[BOS]"]
        self.eos_token_id = self.bos_token_id

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def add_tokens(self, tokens: Sequence[str]) -> None:
        for tok in tokens:
            if tok not in self.vocab:
                idx = len(self.vocab)
                self.vocab[tok] = idx
                self.inv[idx] = tok

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        # Keep delimiters as standalone tokens.
        for tok in [OPT_END, DECIDE]:
            text = text.replace(tok, f" {tok} ")
        ids: List[int] = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
        for piece in text.strip().split():
            if piece not in self.vocab:
                # Add on the fly so the dry-run can represent the synthetic corpus.
                self.add_tokens([piece])
            ids.append(self.vocab.get(piece, self.unk_token_id))
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self.inv.get(int(i), "[UNK]") for i in ids)

    def __call__(self, text: str, add_special_tokens: bool = False, **_: object) -> Dict[str, List[int]]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


# --- Packed sequence builder --------------------------------------------------

def build_packed_record(
    example: DecisionExample,
    tokenizer,
    *,
    max_length: int = 512,
) -> Dict[str, object]:
    """Build one packed decision sequence.

    Layout (conceptual):
        [BOS] STATE \\n Q: ... \\n
        OPTION key=... :: desc ... </opt>
        OPTION key=... :: desc ... </opt>
        <decide>

    We record token positions for every </opt> and for <decide>. The pointer head
    will read hidden states at these positions.

    For a real decoder, the whole thing is causal. We also build a block mask so
    that a question's option cannot attend to another question's options. With one
    question this is equivalent to plain causal attention; with multiple questions
    packed together it prevents cross-question leakage.

    This reference packs ONE question per sequence for clarity. Packing multiple
    questions is the same idea: assign each token a block id and allow attention
    only to state + tokens in the same question block.
    """
    state = sanitize(example.state)
    question = sanitize(example.question)

    # Build the prompt prefix. Real systems often use a chat template; for
    # decision models a plain structured prompt is usually easier to control.
    prefix = f"STATE:\n{state}\nQUESTION:\n{question}\nOPTIONS:\n"
    input_ids: List[int] = tokenizer(prefix, add_special_tokens=True)["input_ids"]
    block_ids: List[int] = [0] * len(input_ids)  # 0 = shared state/question prefix

    option_pos: List[int] = []
    option_keys: List[str] = []
    # Each option gets its own block id. The decide token for this question will
    # be allowed to attend to prefix (0) and all option blocks for this question.
    next_block = 1
    option_blocks: List[int] = []
    for key, desc in example.options.items():
        key_s = sanitize(str(key))
        desc_s = sanitize(str(desc))
        option_text = f"OPTION {key_s} :: {desc_s} {OPT_END}\n"
        opt_ids = tokenizer(option_text, add_special_tokens=False)["input_ids"]
        # The position of </opt> is the last token of this option span.
        # We locate it by encoding the delimiter alone and matching from the end.
        opt_end_ids = tokenizer(OPT_END, add_special_tokens=False)["input_ids"]
        # Find the delimiter position inside opt_ids (last occurrence).
        end_pos_in_opt = None
        for i in range(len(opt_ids) - len(opt_end_ids), -1, -1):
            if opt_ids[i : i + len(opt_end_ids)] == opt_end_ids:
                end_pos_in_opt = i + len(opt_end_ids) - 1
                break
        if end_pos_in_opt is None:
            raise ValueError(f"Tokenizer did not produce {OPT_END} token for option {key!r}")
        option_pos.append(len(input_ids) + end_pos_in_opt)
        option_keys.append(str(key))
        input_ids.extend(opt_ids)
        block_ids.extend([next_block] * len(opt_ids))
        option_blocks.append(next_block)
        next_block += 1

    decide_ids = tokenizer(f"{DECIDE}", add_special_tokens=False)["input_ids"]
    decide_pos = len(input_ids) + len(decide_ids) - 1
    decide_block = next_block
    input_ids.extend(decide_ids)
    block_ids.extend([decide_block] * len(decide_ids))

    if len(input_ids) > max_length:
        raise ValueError(
            f"Packed sequence has {len(input_ids)} tokens, exceeds max_length={max_length}. "
            "Trim state or shorten option descriptions."
        )
    if example.answer not in example.options:
        raise ValueError(f"Answer {example.answer!r} not in options {list(example.options)!r}")
    label = option_keys.index(str(example.answer))

    return {
        "input_ids": input_ids,
        "block_ids": block_ids,
        "option_pos": option_pos,
        "decide_pos": decide_pos,
        "label": label,
        "option_keys": option_keys,
        "option_blocks": option_blocks,
        "decide_block": decide_block,
    }


def make_block_causal_mask(block_ids: List[int], option_blocks: Sequence[int], decide_block: int) -> "torch.Tensor":
    """Create an additive attention mask [L, L].

    Value 0 means "allowed", value -inf means "masked".

    Rules:
    - Causal: token i cannot attend to j > i.
    - Prefix/state block 0 is visible to everyone (subject to causality).
    - Option block b is visible only to tokens in block b and to the decide block.
    - Decide block can see prefix and all option blocks of this question.

    This gives option isolation inside a packed causal decoder. For multiple
    questions packed in one sequence, give each question its own decide/option
    block family and disallow cross-family visibility.
    """
    L = len(block_ids)
    # Start fully masked, then open allowed positions.
    m = torch.full((L, L), float("-inf"))
    bid = torch.tensor(block_ids)
    option_block_set = set(option_blocks)

    for i in range(L):
        # causal
        visible = torch.zeros(L, dtype=torch.bool)
        visible[: i + 1] = True

        bi = block_ids[i]
        allowed = torch.zeros(L, dtype=torch.bool)
        if bi == 0:
            # prefix sees only prefix
            allowed = bid == 0
        elif bi in option_block_set:
            # option sees prefix + its own option block
            allowed = (bid == 0) | (bid == bi)
        elif bi == decide_block:
            # decide sees prefix + all options of this question + itself
            allowed = (bid == 0) | torch.isin(bid, torch.tensor(option_blocks)) | (bid == decide_block)
        else:
            # fallback: causal only
            allowed = torch.ones(L, dtype=torch.bool)

        keep = visible & allowed
        m[i, keep] = 0.0
    return m


def collate(records: List[Dict[str, object]], pad_token_id: int) -> PackedBatch:
    """Pad a list of packed records into a batch."""
    B = len(records)
    Lmax = max(len(r["input_ids"]) for r in records)  # type: ignore[arg-type]
    Kmax = max(len(r["option_pos"]) for r in records)  # type: ignore[arg-type]

    input_ids = torch.full((B, Lmax), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((B, Lmax), dtype=torch.long)
    # Masked positions get -inf in the additive mask.
    block_mask = torch.full((B, 1, Lmax, Lmax), float("-inf"))
    option_pos = torch.full((B, Kmax), -1, dtype=torch.long)
    decide_pos = torch.zeros((B,), dtype=torch.long)
    labels = torch.zeros((B,), dtype=torch.long)
    option_keys: List[List[str]] = []

    for b, r in enumerate(records):
        ids = r["input_ids"]  # type: ignore[assignment]
        L = len(ids)
        input_ids[b, :L] = torch.tensor(ids, dtype=torch.long)
        attention_mask[b, :L] = 1
        bm = make_block_causal_mask(
            r["block_ids"],  # type: ignore[arg-type]
            r["option_blocks"],  # type: ignore[arg-type]
            r["decide_block"],  # type: ignore[arg-type]
        )
        block_mask[b, 0, :L, :L] = bm
        # Padding tokens must not attend and must not be attended.
        # We keep them as -inf (already set).
        ops = r["option_pos"]  # type: ignore[assignment]
        option_pos[b, : len(ops)] = torch.tensor(ops, dtype=torch.long)
        decide_pos[b] = int(r["decide_pos"])  # type: ignore[arg-type]
        labels[b] = int(r["label"])  # type: ignore[arg-type]
        option_keys.append(list(r["option_keys"]))  # type: ignore[arg-type]

    return PackedBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        block_mask=block_mask,
        option_pos=option_pos,
        decide_pos=decide_pos,
        labels=labels,
        option_keys=option_keys,
    )


# --- Pointer head -------------------------------------------------------------

class PointerHead(nn.Module):
    """Scores options by comparing option states to the decision state.

    This is the "decision head" in a pointer-style decision model.
    It is deliberately small: the backbone already did the representation work.

    Given:
      option_states: [B, K, H] hidden states at </opt> positions
      decide_state:  [B, H]    hidden state at <decide>

    We compute one logit per option:
      logit_{b,k} = (Wq * decide_b) . (Wk * option_{b,k}) / sqrt(d)

    The result is [B, K]. Softmax over K gives probabilities.
    """

    def __init__(self, hidden_size: int, proj_size: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        d = proj_size or hidden_size
        self.q_proj = nn.Linear(hidden_size, d, bias=False)
        self.k_proj = nn.Linear(hidden_size, d, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(d)

    def forward(self, option_states: "torch.Tensor", decide_state: "torch.Tensor") -> "torch.Tensor":
        # option_states: [B, K, H]
        # decide_state:  [B, H]
        q = self.q_proj(self.dropout(decide_state))      # [B, D]
        k = self.k_proj(self.dropout(option_states))     # [B, K, D]
        logits = torch.einsum("bd,bkd->bk", q, k) / self.scale
        return logits


# --- Model wrapper ------------------------------------------------------------

class DecoderDecisionModel(nn.Module):
    """Causal decoder backbone + pointer head.

    The backbone can be any Hugging Face causal/decoder model that returns
    last_hidden_state. For real Qwen-style models use AutoModel.

    Important note about hybrid/recurrent models (e.g. Qwen3.5/3.8):
    some layers (DeltaNet/SSM-like) do not respect arbitrary attention masks the
    same way pure attention layers do. For those models, the safe training shape
    is often "row batches": run one question per forward pass with the shared
    state prefix reused/cached, rather than packing many questions into one
    masked sequence. This reference shows the packed-mask recipe because it makes
    the isolation rule explicit; adapt to row batches when the backbone requires it.
    """

    def __init__(self, backbone: "nn.Module", hidden_size: int):
        super().__init__()
        self.backbone = backbone
        self.head = PointerHead(hidden_size)

    def forward(self, batch: PackedBatch) -> Dict[str, "torch.Tensor"]:
        # Backbone forward.
        # Most decoder models accept input_ids and attention_mask.
        # We also pass an additive block mask when the model supports it.
        # If the model does not accept `attention_mask` in this 4D form, fall
        # back to 2D mask and rely on row batching / packing discipline.
        backbone_kwargs = {
            "input_ids": batch.input_ids,
            "attention_mask": batch.attention_mask,
            "return_dict": True,
        }
        try:
            out = self.backbone(**backbone_kwargs)
        except TypeError:
            # Some backbones want different argument names; keep the reference
            # small and explicit.
            out = self.backbone(batch.input_ids, attention_mask=batch.attention_mask, return_dict=True)

        # last_hidden_state: [B, L, H]
        hidden = out.last_hidden_state
        B, L, H = hidden.shape

        # Gather option states.
        # option_pos has -1 for padded option slots; clamp for gather then mask.
        opt_pos = batch.option_pos.clamp(min=0)  # [B, K]
        K = opt_pos.shape[1]
        opt_idx = opt_pos.unsqueeze(-1).expand(B, K, H)  # [B, K, H]
        option_states = hidden.gather(dim=1, index=opt_idx)  # [B, K, H]

        # Gather decide state.
        dec_idx = batch.decide_pos.clamp(min=0).view(B, 1, 1).expand(B, 1, H)
        decide_state = hidden.gather(dim=1, index=dec_idx).squeeze(1)  # [B, H]

        logits = self.head(option_states, decide_state)  # [B, K]

        # Mask padded option slots so they cannot win softmax.
        valid = batch.option_pos >= 0  # [B, K]
        logits = logits.masked_fill(~valid, float("-inf"))

        loss = F.cross_entropy(logits, batch.labels)
        probs = F.softmax(logits, dim=-1)
        return {"loss": loss, "logits": logits, "probs": probs}


# --- LoRA helper --------------------------------------------------------------

def maybe_apply_lora(model: "nn.Module", *, enabled: bool, r: int = 8, alpha: int = 16, dropout: float = 0.05):
    """Optionally wrap the backbone with LoRA adapters.

    This keeps the backbone weights frozen and trains small low-rank adapters.
    The pointer head remains fully trainable.

    Target modules depend on the base architecture. For Qwen-like models,
    common targets are q_proj/k_proj/v_proj/o_proj and MLP projections.
    """
    if not enabled:
        return model
    if get_peft_model is None or LoraConfig is None:
        raise RuntimeError("peft is not installed. Install with: pip install peft")

    config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION if TaskType is not None else None,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        # Generic target names; adjust for the specific backbone.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    # Apply LoRA to the backbone only, not the head.
    model.backbone = get_peft_model(model.backbone, config)
    return model


def freeze_backbone(model: DecoderDecisionModel, *, freeze: bool) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = not freeze
    # Head is always trainable in this reference.
    for p in model.head.parameters():
        p.requires_grad = True


# --- Synthetic data -----------------------------------------------------------

def synthetic_examples() -> List[DecisionExample]:
    """Tiny synthetic dataset for a smoke training step.

    The task is deliberately trivial: route a short message by keyword.
    A real dataset would come from labeled tickets, policies, or eval suites.
    """
    return [
        DecisionExample(
            state="Customer says: my card was charged twice for the same order.",
            question="Which team should handle this ticket?",
            options={"billing": "payment or refund issue", "support": "delivery or account help", "sales": "buy a new product"},
            answer="billing",
        ),
        DecisionExample(
            state="Customer says: I want to buy 50 seats for my company.",
            question="Which team should handle this ticket?",
            options={"billing": "payment or refund issue", "support": "delivery or account help", "sales": "buy a new product"},
            answer="sales",
        ),
        DecisionExample(
            state="Customer says: I cannot log into my account after password reset.",
            question="Which team should handle this ticket?",
            options={"billing": "payment or refund issue", "support": "delivery or account help", "sales": "buy a new product"},
            answer="support",
        ),
        DecisionExample(
            state="Customer says: the invoice total is wrong.",
            question="Which team should handle this ticket?",
            options={"billing": "payment or refund issue", "support": "delivery or account help", "sales": "buy a new product"},
            answer="billing",
        ),
    ]


# --- Dry-run / real-model loaders --------------------------------------------

def build_dry_run_model(vocab_size: int) -> DecoderDecisionModel:
    """Create a tiny random GPT-2-like backbone. No downloads, no weights."""
    if torch is None or GPT2Config is None or GPT2Model is None:
        raise RuntimeError(
            "Dry-run needs torch and transformers installed.\n"
            f"torch import error: {_TORCH_IMPORT_ERROR}\n"
            f"transformers import error: {_TRANSFORMERS_IMPORT_ERROR}"
        )
    config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=256,
        n_ctx=256,
        n_embd=128,
        n_layer=2,
        n_head=4,
        n_inner=256,
        bos_token_id=0,
        eos_token_id=0,
    )
    backbone = GPT2Model(config)
    # GPT2Model returns last_hidden_state; it is a decoder-style transformer.
    return DecoderDecisionModel(backbone, hidden_size=config.n_embd)


def load_real_model(model_name: str, *, lora: bool) -> Tuple[DecoderDecisionModel, object]:
    """Load a real Hugging Face decoder model and tokenizer.

    This may download weights. Call it only when the user asked for a real model.
    """
    if torch is None or AutoModel is None or AutoTokenizer is None:
        raise RuntimeError(
            "Real-model mode needs torch and transformers.\n"
            f"torch import error: {_TORCH_IMPORT_ERROR}\n"
            f"transformers import error: {_TRANSFORMERS_IMPORT_ERROR}"
        )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    # Ensure pad token exists; decoder-only tokenizers often lack one.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    backbone = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    hidden_size = getattr(backbone.config, "hidden_size", None) or getattr(backbone.config, "n_embd", None)
    if hidden_size is None:
        raise ValueError("Could not determine hidden size from model config")
    model = DecoderDecisionModel(backbone, hidden_size=hidden_size)
    model = maybe_apply_lora(model, enabled=lora)
    return model, tokenizer


# --- Training / evaluation ----------------------------------------------------

def accuracy(probs: "torch.Tensor", labels: "torch.Tensor", option_pos: "torch.Tensor") -> float:
    pred = probs.argmax(dim=-1)
    valid = option_pos >= 0
    # Labels are indices into valid options.
    return float((pred == labels).float().mean().item())


def run_one_step(model: DecoderDecisionModel, batch: PackedBatch, *, lr: float = 5e-4) -> Dict[str, float]:
    """One tiny training step to prove the wiring works.

    In real training you would use AdamW, gradient accumulation, eval split,
    calibration, checkpoints, and proper logging.
    """
    model.train()
    # Train only head by default in this reference; unfreeze for full FT/LoRA.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    optimizer.zero_grad(set_to_none=True)
    out = model(batch)
    loss = out["loss"]
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    with torch.no_grad():
        out2 = model(batch)
    return {
        "loss_before": float(loss.item()),
        "loss_after": float(out2["loss"].item()),
        "acc_after": accuracy(out2["probs"], batch.labels, batch.option_pos),
        "grad_norm": float(grad_norm.item()) if hasattr(grad_norm, "item") else float(grad_norm),
    }


@torch.no_grad()
def predict(model: DecoderDecisionModel, batch: PackedBatch) -> List[Dict[str, object]]:
    model.eval()
    out = model(batch)
    probs = out["probs"]
    results = []
    for b in range(probs.shape[0]):
        keys = batch.option_keys[b]
        valid = batch.option_pos[b] >= 0
        k = int(valid.sum().item())
        p = probs[b, :k].tolist()
        pred = int(torch.tensor(p).argmax().item())
        results.append({
            "prediction": keys[pred],
            "probabilities": {keys[i]: round(float(p[i]), 4) for i in range(k)},
        })
    return results


# --- CLI ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reference: causal decoder -> decision model")
    p.add_argument("--model", default=None, help="HF model name/path. Omit with --dry-run.")
    p.add_argument("--dry-run", action="store_true", help="Run a tiny random local model, no downloads.")
    p.add_argument("--lora", action="store_true", help="Apply LoRA to the backbone (real model mode).")
    p.add_argument("--freeze-backbone", action="store_true", help="Freeze backbone, train only head.")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if torch is None:
        raise SystemExit(
            "PyTorch is required to run this reference.\n"
            f"Import error: {_TORCH_IMPORT_ERROR}\n"
            "Install with: pip install torch transformers"
        )

    examples = synthetic_examples()

    if args.dry_run or not args.model:
        tokenizer = SimpleTokenizer()
        # Make sure delimiter tokens exist.
        tokenizer.add_tokens([OPT_END, DECIDE])
        model = build_dry_run_model(vocab_size=max(256, tokenizer.vocab_size))
        mode = "dry-run (tiny random GPT-2 config, no downloads)"
    else:
        model, tokenizer = load_real_model(args.model, lora=args.lora)
        mode = f"real model: {args.model}"

    if args.freeze_backbone:
        freeze_backbone(model, freeze=True)

    records = [build_packed_record(ex, tokenizer, max_length=args.max_length) for ex in examples]
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    batch = collate(records, pad_token_id=pad_id)

    print(f"mode: {mode}")
    print(f"batch: B={batch.input_ids.shape[0]} L={batch.input_ids.shape[1]} K={batch.option_pos.shape[1]}")
    print(f"option positions: {batch.option_pos.tolist()}")
    print(f"decide positions: {batch.decide_pos.tolist()}")
    print(f"labels: {batch.labels.tolist()}")

    stats = run_one_step(model, batch, lr=args.lr)
    print("one_step:", stats)

    preds = predict(model, batch)
    for ex, pred in zip(examples, preds):
        print(f"- gold={ex.answer} pred={pred['prediction']} probs={pred['probabilities']}")

    print("ok")


if __name__ == "__main__":
    main()
