"""Distill detailed answers from gpt-oss-20b into WiseNtry training data.

gpt-oss-20b is OpenAI's open-weight Apache-2.0 model. It is NOT
ChatGPT (closed) and must always be labelled third-party. At ~21B
params it is too large to fine-tune/serve on free Kaggle T4 / free
hosting, so we use it as a teacher/provider and distill validated
detailed answers into the small WiseNtry model.

Usage (server env only, never paste keys in chat):
  HF_TOKEN=... python3 training/distill_gpt_oss.py --dry-run
  HF_TOKEN=... python3 training/distill_gpt_oss.py --limit 50

Without HF_TOKEN/NVIDIA_API_KEY it writes nothing and explains.
Output: training/data/gpt_oss_distillation.jsonl (validated rows).
Gates: script validity, relevance (question keywords), depth
(detailed: >=120 words, example/structure), no placeholders/garble,
dedupe. Rows failing any gate are rejected, never silently kept.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.languages import script_ok  # noqa: E402

OUT = Path(__file__).parent / "data" / "gpt_oss_distillation.jsonl"

PROMPTS = [
    ("How many hours can a Werkstudent work in Germany?", "en"),
    ("Explain UPI simply with an example", "en"),
    ("What is photosynthesis? Explain with an example", "en"),
    ("How does compound interest work? Give a numeric example", "en"),
    ("Explain recursion in Python with an example", "en"),
    ("What are the benefits of regular exercise?", "en"),
    ("Explain the water cycle step by step", "en"),
    ("How do I prepare for a data analyst interview?", "en"),
    ("Write Lokesh name in Telugu text and explain the script", "te"),
    ("Explain monsoon in India with examples", "en"),
]

TEACHER_SYSTEM = (
    "You are a teacher generating training data. Answer in detail: "
    "direct answer first, then explanation, a concrete example, key "
    "points, caveats and next steps. Never one-line answers unless "
    "asked. Use the requested language and correct native script.")


def validate_row(question: str, answer: str, language: str = "en") -> list[str]:
    """Return list of gate failures; empty means accepted."""
    fails = []
    text = (answer or "").strip()
    words = text.split()
    if len(words) < 120:
        fails.append(f"depth: {len(words)} words < 120")
    if not re.search(r"example|for instance|e\.g\.|step|first|key|note",
                     text, re.I):
        fails.append("depth: no example/structure marker")
    q_words = {w for w in re.findall(r"[a-z]{4,}", question.lower())}
    a_words = set(re.findall(r"[a-z]{4,}", text.lower()))
    if q_words and len(q_words & a_words) < max(1, len(q_words) // 3):
        fails.append("relevance: question keywords missing")
    if language != "en" and not script_ok(text, language):
        fails.append(f"script: not valid {language} script")
    if text.count("?") > max(3, len(text) // 20) or "???" in text:
        fails.append("garble: excessive ?")
    if re.search(r"\[(observation|impact|todo|placeholder)", text, re.I):
        fails.append("placeholder text")
    return fails


def build_row(question, answer, language, model):
    return {"messages": [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer.strip()}],
            "kind": "gpt_oss_distillation", "language": language,
            "source": "gpt-oss-teacher", "teacher_model": model,
            "teacher_licence": "Apache-2.0", "third_party": True}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=len(PROMPTS))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    from rag.answer import call_ai, gpt_oss_config
    config = gpt_oss_config()
    if config is None:
        print("No gpt-oss provider configured. Set HF_TOKEN (or "
              "NVIDIA_API_KEY) in server env; optional GPT_OSS_MODEL. "
              "Nothing written.")
        return 2
    print(f"Teacher: {config.model} via {config.provider} "
          "(third-party, Apache-2.0, not ChatGPT)")
    if args.dry_run:
        print(f"Dry run: {min(args.limit, len(PROMPTS))} prompts, "
              "no calls made.")
        return 0
    seen, rows = set(), []
    for question, language in PROMPTS[:args.limit]:
        answer = call_ai(config, [
            {"role": "system", "content": TEACHER_SYSTEM},
            {"role": "user", "content": question}])
        fails = validate_row(question, answer, language)
        key = re.sub(r"\W+", " ", answer.lower())[:200]
        if fails or key in seen:
            print(f"REJECT {question[:50]}: {fails or 'duplicate'}")
            continue
        seen.add(key)
        rows.append(build_row(question, answer, language, config.model))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Accepted {len(rows)} validated rows -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
