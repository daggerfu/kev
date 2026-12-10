#!/usr/bin/env python3
"""Probe every local Ollama decision model on one fixed workload.

For each model the script

1. sends the same three-question request (the support ticket from chapter 1),
2. repeats it a few times and records the latency of the decision endpoint,
3. scores the model on a small labelled slice of `evals/smoke-v1`, with the
   option list cut down to 25 so that models capped at 26 options can answer,
4. writes `book/data/ollama-probe.json` and `book/data/ollama-probe.md`; the
   Markdown table is what chapter 2 includes, so the book never hand-copies
   numbers out of a run.

Run:

    uv run python book/code/python/ollama_probe.py            # all installed
    uv run python book/code/python/ollama_probe.py laya tev1:0.8b --rows 10

    # rebuild the table from a finished run (adds /api/show metadata)
    uv run python book/code/python/ollama_probe.py --render book/data/ollama-probe.json

Numbers are only comparable within one machine. The book reports a CPU-only
container (2 vCPU, 12 GB RAM, no GPU); a laptop or a GPU runner will be much
faster and may change the ordering.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
API = "http://127.0.0.1:11434"
KEEP_ALIVE = "10m"

STATE = (
    "Shoes arrived two weeks late and in the wrong size. "
    "I also see two charges on my card."
)

QUESTIONS = {
    "route": {
        "type": "choice",
        "instructions": "Which team should handle this message?",
        "criteria": {
            "billing": "Charges, invoices, refunds and payment problems",
            "returns": "Exchanges, wrong items and damaged goods",
            "technical": "App errors, integrations and account access",
        },
    },
    "refund": {
        "type": "noul",
        "instructions": "Is the customer explicitly asking for a refund?",
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgently should a human respond?",
        "criteria": ["Routine", "Soon", "Immediate"],
    },
}


def post(path: str, payload: dict, timeout: float = 900) -> dict:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        API + path, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def installed() -> list[str]:
    with urllib.request.urlopen(API + "/api/tags", timeout=30) as resp:
        tags = json.loads(resp.read().decode())["models"]
    return [t["name"] for t in tags]


def unload(model: str) -> None:
    try:
        post("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
    except (urllib.error.URLError, TimeoutError):
        pass


def ask(model: str, state, questions, keep_alive: str = KEEP_ALIVE) -> tuple[dict, float]:
    started = time.perf_counter()
    out = post(
        "/v1/systemone",
        {"model": model, "state": state, "questions": questions, "keep_alive": keep_alive},
    )
    return out, (time.perf_counter() - started) * 1000


def latency_runs(model: str, repeats: int) -> dict:
    try:
        ask(model, STATE, QUESTIONS)  # warm: load weights, compile, fill caches
    except Exception as exc:  # noqa: BLE001 - report, do not crash the sweep
        return {"error": f"{type(exc).__name__}: {exc}"}
    times, usage = [], None
    for _ in range(repeats):
        out, ms = ask(model, STATE, QUESTIONS)
        times.append(ms)
        usage = out.get("usage", usage)
    return {
        "ms": round(statistics.median(times)),
        "ms_all": [round(t) for t in times],
        "input_tokens": (usage or {}).get("input_tokens"),
        "answers": out.get("answers"),
    }


def load_rows(path: Path, count: int, seed: int) -> list[dict]:
    """Read a Kev suite partition and cut every choice question to 25 options."""
    rng = random.Random(seed)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        record = json.loads(json.dumps(record))  # copy; we mutate the criteria
        for question in record["questions"].values():
            if question.get("type") != "choice" or len(question["criteria"]) <= 25:
                continue
            label = question["label"]
            others = [k for k in question["criteria"] if k != label]
            keep = [label] + rng.sample(others, 24)
            rng.shuffle(keep)
            question["criteria"] = {k: question["criteria"][k] for k in keep}
        rows.append(record)
        if len(rows) == count:
            break
    return rows


def score(model: str, rows: list[dict]) -> dict:
    correct, confidences, times, parse_failures = 0, [], [], 0
    misses = []
    for record in rows:
        state = record["state"]
        questions = {
            qid: {k: v for k, v in q.items() if k != "label"}
            for qid, q in record["questions"].items()
        }
        out, ms = ask(model, state, questions)
        times.append(ms)
        for qid, answer in out.get("answers", {}).items():
            label = record["questions"][qid]["label"]
            if answer.get("type") != "choice":
                parse_failures += 1
                continue
            confidences.append(answer.get("confidence", 0.0))
            if answer.get("choice") == label:
                correct += 1
            else:
                misses.append({"id": record["_meta"]["id"], "want": label, "got": answer.get("choice")})
    n = len(rows)
    return {
        "n": n,
        "accuracy": round(correct / n, 3) if n else None,
        "mean_confidence": round(statistics.fmean(confidences), 3) if confidences else None,
        "median_ms": round(statistics.median(times)) if times else None,
        "parse_failures": parse_failures,
        "misses": misses[:5],
    }


def describe(model: str) -> dict:
    """Read what `ollama show` prints: family, size, quantization, capabilities."""
    try:
        info = post("/api/show", {"model": model}, timeout=120)
    except Exception:  # noqa: BLE001 - metadata is nice to have, not required
        return {}
    details = info.get("details") or {}
    ctx = None
    for key, value in (info.get("model_info") or {}).items():
        if key.endswith(".context_length"):
            ctx = value
    match = re.search(r"num_ctx\s+(\d+)", info.get("parameters") or "")
    return {
        "family": details.get("family"),
        "parameters": details.get("parameter_size"),
        "quantization": details.get("quantization_level"),
        "context_length": ctx,
        "num_ctx": int(match.group(1)) if match else None,
        "capabilities": info.get("capabilities") or [],
    }


def fmt_params(value: str | None) -> str:
    """421.03M -> 421M, 2.7B -> 2.7B: three significant digits read better in a table."""
    match = re.fullmatch(r"([\d.]+)([MBT])", value or "")
    if not match:
        return value or "—"
    number, unit = float(match.group(1)), match.group(2)
    text = f"{number:.0f}" if number >= 100 else f"{number:.1f}"
    return text.removesuffix(".0") + unit


def md_fragment(payload: dict) -> str:
    """The comparison table included by chapter 2; kept in sync with the JSON."""
    kinds = {"decision": "текст", "completion": "текст", "vision": "изображения", "audio": "аудио"}
    lines = [
        "| Модель | Парам. | Квант. | Вход | `num_ctx` | мс | Ток. | Точн. | `confidence` |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name, entry in payload["results"].items():
        meta = entry.get("meta") or {}
        lat = entry.get("latency") or {}
        acc = entry.get("accuracy") or {}
        caps = meta.get("capabilities") or []
        kind = ", ".join(dict.fromkeys(kinds.get(c, c) for c in caps)) or "—"
        cells = [
            f"`{name}`",
            fmt_params(meta.get("parameters")),
            meta.get("quantization") or "—",
            kind,
            str(meta.get("num_ctx") or "—"),
        ]
        if "error" in lat:
            cells += ["ошибка", "—", "—", "—"]
        else:
            cells += [
                str(lat.get("ms", "—")),
                str(lat.get("input_tokens", "—")),
                str(acc.get("accuracy", "—")),
                str(acc.get("mean_confidence", "—")),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="default: every installed model")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rows", type=int, default=10, help="labelled rows for accuracy; 0 disables")
    parser.add_argument("--suite", default="evals/smoke-v1/development.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="book/data/ollama-probe.json")
    parser.add_argument("--timeout", type=float, default=900, help="per-request seconds")
    parser.add_argument("--render", metavar="JSON", help="rebuild the Markdown table from a finished probe JSON")
    args = parser.parse_args()

    global KEEP_ALIVE  # noqa: PLW0603 - keep_alive is a module-level default
    table = ROOT / "book/data/ollama-probe.md"

    if args.render:
        payload = json.loads((ROOT / args.render).read_text(encoding="utf-8"))
        for name, entry in payload["results"].items():
            entry["meta"] = entry.get("meta") or describe(name)
        table.write_text(md_fragment(payload), encoding="utf-8")
        print(table.read_text(encoding="utf-8"))
        print(f"wrote {table}")
        return

    rows = []
    if args.rows:
        rows = load_rows(ROOT / args.suite, args.rows, args.seed)

    results = {}
    for model in args.models or installed():
        print(f"== {model}", flush=True)
        entry: dict = {"model": model, "meta": describe(model)}
        entry["latency"] = latency_runs(model, args.repeats)
        if rows and "error" not in entry["latency"]:
            entry["accuracy"] = score(model, rows)
        unload(model)
        results[model] = entry
        print(json.dumps(entry.get("latency", {}).get("ms", entry.get("latency")), ensure_ascii=False), flush=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"api": API, "rows": len(rows), "results": results}
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(md_fragment(payload), encoding="utf-8")

    print("\n" + table.read_text(encoding="utf-8"))
    print(f"wrote {out} and {table}")


if __name__ == "__main__":
    main()
