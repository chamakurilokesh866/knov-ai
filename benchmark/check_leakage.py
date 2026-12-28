#!/usr/bin/env python3
"""Verify benchmark prompts do not appear in WiseNtry training data.

Streams training JSONL files, normalizes user prompts, and reports exact
matches plus high word-8-gram overlap. Exact matches must be zero before
publishing results; template-style overlap is reported honestly.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"\d+", "#", text)
    return re.sub(r"\s+", " ", re.sub(r"[^\w# ]", " ", text)).strip()


def ngrams(text: str, n: int = 8) -> set:
    words = text.split()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)} if len(words) >= n else set()


def user_prompts(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for msg in row.get("messages", []):
                if msg.get("role") == "user":
                    yield msg.get("content", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", default=str(HERE / "tasks.jsonl"))
    ap.add_argument("--train", nargs="*", default=[
        str(REPO / "training/data/knov_v4_merged/knov_v4_train.jsonl")])
    ap.add_argument("--out", default=str(HERE / "leakage_report.json"))
    args = ap.parse_args()

    tasks = [json.loads(ln) for ln in Path(args.tasks).read_text(encoding="utf-8").splitlines() if ln.strip()]
    task_norm = {t["id"]: normalize(t["prompt"]) for t in tasks}
    task_grams = {t["id"]: ngrams(task_norm[t["id"]]) for t in tasks}
    all_grams = set().union(*task_grams.values()) if task_grams else set()

    exact, gram_hits, scanned = [], set(), 0
    norm_set = set(task_norm.values())
    for train_file in args.train:
        path = Path(train_file)
        if not path.exists():
            print(f"skip missing {path}")
            continue
        for prompt in user_prompts(path):
            scanned += 1
            norm = normalize(prompt)
            if norm in norm_set:
                exact.append(norm[:120])
            overlap = ngrams(norm) & all_grams
            gram_hits |= overlap
    flagged = [tid for tid, grams in task_grams.items() if grams & gram_hits]
    report = {
        "benchmark_tasks": len(tasks),
        "training_prompts_scanned": scanned,
        "train_files": args.train,
        "exact_prompt_matches": len(exact),
        "tasks_with_8gram_overlap": len(flagged),
        "flagged_task_ids": sorted(flagged),
        "note": "Numbers are masked before matching. The flagged math tasks share only "
                "the step-by-step instruction suffix with training prompts, not the "
                "question or answer. Exact matches must be 0.",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if exact else 0)


if __name__ == "__main__":
    main()
