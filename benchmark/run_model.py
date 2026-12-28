#!/usr/bin/env python3
"""Run benchmark tasks against a model/system and write predictions JSONL.

Adapters:
  knov-live  WiseNtry web app  POST {base}/api/ask {"question": ...} -> {"answer": ...}
             (whole product: routing, tools, research — label it as a system)
  openai     any OpenAI-compatible /chat/completions endpoint (key from env)
  ollama     local Ollama /api/chat
  hf         local Hugging Face transformers model (optional dependency)
  file       replay answers from a JSONL of {"id","response"} (manual runs)

Examples (base vs v4 vs E2B, same tasks, temperature 0):
  python3 run_model.py --adapter knov-live --model-name knov-live-app \
      --out results/knov-live.jsonl
  python3 run_model.py --adapter openai --base-url http://localhost:8000/v1 \
      --model LokeshUE/knov-1b-v4 --model-name knov-v4 --out results/knov-v4.jsonl
  python3 run_model.py --adapter hf --model google/gemma-4-E2B-it \
      --model-name base-e2b --out results/base-e2b.jsonl
  python3 score.py results/*.jsonl --out-md results/REPORT.md
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEM = ("You are WiseNtry AI. Answer helpfully, in the user's language and script, "
          "with detail by default and honest uncertainty.")


def http_json(url, payload, headers=None, timeout=120):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_caller(args):
    if args.adapter == "knov-live":
        base = args.base_url.rstrip("/")
        def call(prompt):
            data = http_json(f"{base}/api/ask", {"question": prompt}, timeout=args.timeout)
            return data.get("answer") or data.get("answer_full") or ""
        return call
    if args.adapter == "openai":
        base = args.base_url.rstrip("/")
        key = os.environ.get(args.api_key_env, "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        def call(prompt):
            data = http_json(f"{base}/chat/completions", {
                "model": args.model, "temperature": 0,
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": prompt}],
            }, headers, timeout=args.timeout)
            return data["choices"][0]["message"]["content"]
        return call
    if args.adapter == "ollama":
        base = args.base_url.rstrip("/")
        def call(prompt):
            data = http_json(f"{base}/api/chat", {
                "model": args.model, "stream": False, "options": {"temperature": 0},
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": prompt}],
            }, timeout=args.timeout)
            return data["message"]["content"]
        return call
    if args.adapter == "hf":
        from transformers import pipeline  # optional, GPU recommended
        pipe = pipeline("text-generation", model=args.model,
                        device_map="auto", torch_dtype="auto")
        def call(prompt):
            out = pipe([{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt}],
                       max_new_tokens=args.max_tokens, do_sample=False)
            gen = out[0]["generated_text"]
            return gen[-1]["content"] if isinstance(gen, list) else str(gen)
        return call
    if args.adapter == "file":
        answers = {}
        for ln in Path(args.answers).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                answers[row["id"]] = row.get("response", "")
        return None, answers
    raise SystemExit(f"unknown adapter {args.adapter}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True,
                    choices=["knov-live", "openai", "ollama", "hf", "file"])
    ap.add_argument("--model", default="", help="model id for openai/ollama/hf")
    ap.add_argument("--model-name", required=True, help="label stored in predictions")
    ap.add_argument("--base-url", default="https://documind-ai-h4cm.onrender.com")
    ap.add_argument("--api-key-env", default="BENCH_API_KEY")
    ap.add_argument("--answers", default="", help="for --adapter file")
    ap.add_argument("--tasks", default=str(HERE / "tasks.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--category", default="", help="only this category")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--resume", action="store_true", help="skip ids already in --out")
    args = ap.parse_args()

    tasks = [json.loads(ln) for ln in Path(args.tasks).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.category:
        tasks = [t for t in tasks if t["category"] == args.category]
    if args.limit:
        tasks = tasks[:args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and out.exists():
        done = {json.loads(ln)["id"] for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()}
        tasks = [t for t in tasks if t["id"] not in done]
    print(f"{args.model_name}: {len(tasks)} tasks ({len(done)} already done)")

    made = make_caller(args)
    if args.adapter == "file":
        _, answers = made
        rows = [{"id": t["id"], "model": args.model_name,
                 "response": answers.get(t["id"], ""), "latency_ms": None} for t in tasks]
    else:
        call = made
        def one(task):
            start = time.time()
            try:
                response, error = call(task["prompt"]), None
            except Exception as exc:  # keep going; empty answer scores as wrong
                response, error = "", f"{type(exc).__name__}: {exc}"
            row = {"id": task["id"], "model": args.model_name, "response": response,
                   "latency_ms": round((time.time() - start) * 1000, 1)}
            if error:
                row["error"] = error
            return row
        workers = 1 if args.adapter == "hf" else max(1, args.concurrency)
        rows = []
        mode = "a" if args.resume else "w"
        # Stream results to disk as they finish so long runs are resumable.
        with out.open(mode, encoding="utf-8") as fh, \
                ThreadPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(one, tasks):
                rows.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
        errors = sum(1 for r in rows if r.get("error"))
        print(f"wrote {len(rows)} predictions to {out} ({errors} errors)")
        return
    mode = "a" if args.resume else "w"
    with out.open(mode, encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    errors = sum(1 for r in rows if r.get("error"))
    print(f"wrote {len(rows)} predictions to {out} ({errors} errors)")


if __name__ == "__main__":
    main()
