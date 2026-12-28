# WiseNtry Public Benchmark — Proof Pack

A small, reproducible, held-out benchmark for WiseNtry models and the WiseNtry app.
Anyone can rerun it: tasks, checkers, scorer and runner are all in this folder,
stdlib-only Python, no API key needed for scoring.

## What it measures (235 tasks, v1.0.0)

| Category | Tasks | What it proves |
|---|---:|---|
| indic_native | 42 | Answering in native script: te hi ta bn mr kn ml gu pa ur or de |
| indic_romanized | 30 | Replying in romanized Indic (Latin script), e.g. "meeru ela unnaru" |
| math | 40 | Arithmetic, %, algebra, sequences, geometry — computed answers |
| finance | 20 | GST, EMI, SIP, interest, BMI, discount — computed answers |
| code | 30 | Python functions judged by hidden asserts, not by eye |
| doc_rag | 30 | Answering only from a given document + abstaining when absent |
| instruction | 23 | Format/scope obedience: JSON only, exact bullets, one word, corrections |
| reasoning | 20 | Logic, dates, units, probability, word problems |

## Honesty rules (read before publishing numbers)

- **Held out:** tasks were authored for this benchmark and never trained on.
  `check_leakage.py` scans the v4 training file (247,732 user prompts):
  **0 exact prompt matches**. 6 math tasks share only the step-by-step
  instruction suffix with training prompts — disclosed in `leakage_report.json`.
- **Author-labelled:** this is our own test, not an independent leaderboard.
  Say "WiseNtry public benchmark v1.0.0", never "general accuracy".
- **System vs model:** the live app (routing + tools + research) is a *system*
  result. Raw model results must come from the model endpoint/HF weights.
  Never mix the two in one claim.
- **Same version, same settings:** compare only runs on the same
  `manifest.json` hash, temperature 0, same system prompt.
- **Missing = wrong:** unanswered/errored tasks never count as correct.
- Publish the predictions file and report together so anyone can rescore.

## Run it

```bash
cd benchmark
python3 build_tasks.py          # regenerate tasks.jsonl + manifest.json
python3 check_leakage.py        # must report 0 exact matches

# 1) Live WiseNtry app (system result)
python3 run_model.py --adapter knov-live --model-name knov-live-app \
    --out results/knov-live.jsonl

# 2) Raw models when ready — base vs v4 vs E2B (OpenAI-compatible server,
#    Ollama, or local Hugging Face weights)
python3 run_model.py --adapter openai --base-url http://localhost:8000/v1 \
    --model Qwen/Qwen2.5-1.5B-Instruct --model-name base-qwen-1.5b \
    --out results/base-qwen.jsonl
python3 run_model.py --adapter hf --model LokeshUE/knov-1b-v4 \
    --model-name knov-v4 --out results/knov-v4.jsonl
python3 run_model.py --adapter hf --model google/gemma-4-E2B-it \
    --model-name base-e2b --out results/base-e2b.jsonl
python3 run_model.py --adapter hf --model LokeshUE/knov-e2b-v1 \
    --model-name knov-e2b-v1 --out results/knov-e2b.jsonl

# 3) Score everything into one comparison report
python3 score.py results/*.jsonl --out-json results/report.json \
    --out-md results/REPORT.md
```

API keys, if an endpoint needs one, come from the environment
(`BENCH_API_KEY` by default) — never commit them.

## Files

- `build_tasks.py` — deterministic task generator (seed in manifest)
- `tasks.jsonl` — the 235 tasks with checkers
- `manifest.json` — version, counts, SHA-256 of tasks
- `check_leakage.py` / `leakage_report.json` — training-overlap proof
- `run_model.py` — adapters: knov-live, openai, ollama, hf, file
- `score.py` — accuracy + 95% CI, per category/language, latency p50/p95
- `models.example.json` — the comparison lineup to fill in
- `REPORT_TEMPLATE.md` — fill-in public report (model card / LinkedIn / pitch)
- `results/` — predictions + generated reports

## Scoring notes

- Numeric answers: last number, or the `Final answer:` number, within tolerance.
- Script checks measure the share of letters in the target script
  (native answers must be mostly native; romanized answers mostly Latin).
- Code tasks execute the model's Python in a subprocess with a 5 s timeout.
  Only score outputs from models you trust to run locally.
- Abstention tasks pass only if the model says the document does not contain
  the answer instead of inventing one.
