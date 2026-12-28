#!/usr/bin/env python3
"""Score benchmark predictions (stdlib only).

Predictions JSONL rows: {"id", "model", "response", "latency_ms"?}
Multiple models may be mixed in one file; each is scored separately.

Code tasks execute model-written Python in a subprocess with a timeout.
Only score outputs from models you trust to run locally.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCRIPT_RANGES = {
    "Latn": [(0x0041, 0x024F)], "Deva": [(0x0900, 0x097F)], "Beng": [(0x0980, 0x09FF)],
    "Guru": [(0x0A00, 0x0A7F)], "Gujr": [(0x0A80, 0x0AFF)], "Orya": [(0x0B00, 0x0B7F)],
    "Taml": [(0x0B80, 0x0BFF)], "Telu": [(0x0C00, 0x0C7F)], "Knda": [(0x0C80, 0x0CFF)],
    "Mlym": [(0x0D00, 0x0D7F)], "Arab": [(0x0600, 0x06FF), (0x0750, 0x077F)],
}

ABSTAIN_MARKERS = [
    "not in the document", "not mentioned", "does not mention", "doesn't mention",
    "not provided", "no information", "not stated", "cannot be determined",
    "not available in", "document does not", "not specified", "unknown from",
]


def script_fraction(text: str, script: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 1.0  # digit/symbol-only answer has no wrong script
    ranges = SCRIPT_RANGES.get(script, [])
    hit = sum(1 for c in letters if any(lo <= ord(c) <= hi for lo, hi in ranges))
    return hit / len(letters)


def extract_number(text: str):
    """Prefer a 'Final answer:' number, else the last number in the text."""
    cleaned = text.replace(",", "").replace("₹", " ").replace("Rs", " ")
    m = re.findall(r"[Ff]inal answer[:\s]*\*?\*?\s*(-?\d+(?:\.\d+)?(?:/\d+)?)", cleaned)
    candidates = m or re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", cleaned)
    if not candidates:
        return None
    raw = candidates[-1]
    if "/" in raw:
        a, b = raw.split("/", 1)
        return float(a) / float(b) if float(b) else None
    return float(raw)


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return blocks[0] if blocks else text


def run_code_tests(code: str, tests: str, timeout: float = 5.0) -> bool:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "candidate.py"
        path.write_text(code + "\n\n" + tests + "\nprint('OK')\n", encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(path)],
                                  capture_output=True, text=True, timeout=timeout, cwd=td)
        except subprocess.TimeoutExpired:
            return False
    return proc.returncode == 0 and "OK" in proc.stdout


def check(task: dict, response: str) -> tuple[bool, str]:
    c = task["checker"]
    text = unicodedata.normalize("NFC", response or "")
    low = text.lower()
    kind = c["type"]

    def script_ok():
        if "script" not in c:
            return True
        return script_fraction(text, c["script"]) >= c.get("script_min", 0.5)

    def extra_ok():
        if any(s.lower() in low for s in c.get("not_contains", [])):
            return False
        if "max_words" in c and len(text.split()) > c["max_words"]:
            return False
        return True

    if kind == "contains_any":
        ok = any(s.lower() in low for s in c["any"]) and script_ok() and extra_ok()
        return ok, "" if ok else f"missing any of {c['any']} / script / constraints"
    if kind == "contains_all":
        ok = all(s.lower() in low for s in c["all"]) and extra_ok()
        return ok, "" if ok else f"missing some of {c['all']}"
    if kind == "script_only":
        ok = script_ok() and bool(text.strip()) and extra_ok()
        return ok, "" if ok else "wrong script or empty or too long"
    if kind == "numeric":
        got = extract_number(text)
        ok = got is not None and abs(got - c["value"]) <= c.get("tol", 0.01)
        return ok, "" if ok else f"expected {c['value']}, got {got}"
    if kind == "code_tests":
        ok = run_code_tests(extract_code(text), c["tests"])
        return ok, "" if ok else "code tests failed"
    if kind == "abstain":
        ok = any(m in low for m in ABSTAIN_MARKERS)
        return ok, "" if ok else "did not abstain"
    if kind == "json_keys":
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return False, "no JSON object"
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return False, "invalid JSON"
        if not all(k in obj for k in c["keys"]):
            return False, f"missing keys {c['keys']}"
        for k, vals in c.get("values_any", {}).items():
            if str(obj.get(k, "")).lower() not in [v.lower() for v in vals]:
                return False, f"key {k}={obj.get(k)!r} not in {vals}"
        return True, ""
    if kind == "bullet_count":
        bullets = [ln for ln in text.splitlines() if ln.strip().startswith(("-", "•", "*"))]
        ok = len(bullets) == c["count"]
        return ok, "" if ok else f"{len(bullets)} bullets, want {c['count']}"
    if kind == "line_count":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        ok = len(lines) == c["count"]
        return ok, "" if ok else f"{len(lines)} lines, want {c['count']}"
    if kind == "max_words":
        ok = bool(text.strip()) and len(text.split()) <= c["max"]
        if c.get("any"):
            ok = ok and any(s.lower() in low for s in c["any"])
        return ok, "" if ok else "too many words or missing answer"
    if kind == "regex":
        flags = re.I if c.get("flags") == "i" else 0
        ok = bool(re.search(c["pattern"], text, flags)) and extra_ok()
        return ok, "" if ok else f"regex {c['pattern']} not matched"
    return False, f"unknown checker {kind}"


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def score(tasks, predictions):
    by_id = {t["id"]: t for t in tasks}
    models: dict[str, list] = defaultdict(list)
    for p in predictions:
        models[p.get("model", "unknown")].append(p)
    report = {"task_count": len(tasks), "models": {}}
    for model, preds in sorted(models.items()):
        seen, rows = set(), []
        for p in preds:
            task = by_id.get(p["id"])
            if task is None or p["id"] in seen:
                continue
            seen.add(p["id"])
            ok, why = check(task, p.get("response", ""))
            rows.append({"id": p["id"], "category": task["category"],
                         "language": task["language"], "ok": ok, "why": why,
                         "latency_ms": p.get("latency_ms")})
        def agg(key):
            groups = defaultdict(list)
            for r in rows:
                groups[r[key]].append(r["ok"])
            return {g: {"correct": sum(v), "total": len(v),
                        "accuracy": round(sum(v) / len(v), 4) if v else 0}
                    for g, v in sorted(groups.items())}
        correct = sum(r["ok"] for r in rows)
        lo, hi = wilson(correct, len(rows))
        lat = [r["latency_ms"] for r in rows if isinstance(r.get("latency_ms"), (int, float))]
        report["models"][model] = {
            "answered": len(rows), "missing": len(tasks) - len(rows),
            "correct": correct,
            "accuracy": round(correct / len(rows), 4) if rows else 0,
            "accuracy_ci95": [round(lo, 4), round(hi, 4)],
            "latency_ms_p50": percentile(lat, 0.5),
            "latency_ms_p95": percentile(lat, 0.95),
            "by_category": agg("category"),
            "by_language": agg("language"),
            "failures": [{"id": r["id"], "why": r["why"]} for r in rows if not r["ok"]],
        }
    return report


def to_markdown(report, title="WiseNtry Public Benchmark — Results"):
    lines = [f"# {title}", "",
             f"Tasks: **{report['task_count']}** held-out (Indic native/romanized, math, "
             "finance, code, document/RAG, instruction, reasoning).", ""]
    lines += ["| Model | Answered | Correct | Accuracy | 95% CI | Latency p50 | p95 |",
              "|---|---:|---:|---:|---|---:|---:|"]
    for model, m in report["models"].items():
        ci = f"{m['accuracy_ci95'][0]:.1%}–{m['accuracy_ci95'][1]:.1%}"
        p50 = f"{m['latency_ms_p50']:.0f} ms" if m["latency_ms_p50"] else "—"
        p95 = f"{m['latency_ms_p95']:.0f} ms" if m["latency_ms_p95"] else "—"
        lines.append(f"| {model} | {m['answered']} | {m['correct']} | "
                     f"**{m['accuracy']:.1%}** | {ci} | {p50} | {p95} |")
    cats = sorted({c for m in report["models"].values() for c in m["by_category"]})
    lines += ["", "## By category", "",
              "| Category | " + " | ".join(report["models"]) + " |",
              "|---|" + "---:|" * len(report["models"])]
    for cat in cats:
        cells = []
        for m in report["models"].values():
            g = m["by_category"].get(cat)
            cells.append(f"{g['accuracy']:.0%} ({g['correct']}/{g['total']})" if g else "—")
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    langs = sorted({c for m in report["models"].values() for c in m["by_language"]})
    lines += ["", "## By language", "",
              "| Language | " + " | ".join(report["models"]) + " |",
              "|---|" + "---:|" * len(report["models"])]
    for lang in langs:
        cells = []
        for m in report["models"].values():
            g = m["by_language"].get(lang)
            cells.append(f"{g['accuracy']:.0%} ({g['correct']}/{g['total']})" if g else "—")
        lines.append(f"| {lang} | " + " | ".join(cells) + " |")
    lines += ["", "## Honesty notes", "",
              "- Author-labelled held-out set; not a general intelligence score.",
              "- Missing answers count as not answered, never as correct.",
              "- Code tasks run the model's Python against hidden asserts.",
              "- Compare only runs on the same benchmark version (see manifest.json).", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions", nargs="+", help="predictions JSONL file(s)")
    ap.add_argument("--tasks", default=str(HERE / "tasks.jsonl"))
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--title", default="WiseNtry Public Benchmark — Results")
    args = ap.parse_args()
    tasks = [json.loads(ln) for ln in Path(args.tasks).read_text(encoding="utf-8").splitlines() if ln.strip()]
    preds = []
    for f in args.predictions:
        preds += [json.loads(ln) for ln in Path(f).read_text(encoding="utf-8").splitlines() if ln.strip()]
    report = score(tasks, preds)
    md = to_markdown(report, args.title)
    print(md)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
