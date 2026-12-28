# WiseNtry Benchmark Report — <MODEL NAME> (<DATE>)

> Fill every field. Delete nothing. Publish predictions + this report together.

## Setup (reproducibility)

- Benchmark: WiseNtry Public Benchmark v<version>, tasks SHA-256 `<from manifest.json>`
- Tasks: 235 held-out (Indic native/romanized, math, finance, code, doc/RAG,
  instruction, reasoning). Leakage check: 0 exact matches vs training data.
- Model/system: <exact name + version/commit> — <raw model | live app system>
- Base model & licence: <e.g. Qwen2.5-1.5B-Instruct, Apache-2.0 / Gemma-4 E2B, Apache-2.0>
- Training data: <rows, sources, teacher data labelled third-party>
- Decoding: temperature 0, max tokens <n>, system prompt as in run_model.py
- Hardware/endpoint: <GPU / API / live URL>, date run: <YYYY-MM-DD>
- Predictions file: `results/<file>.jsonl` (attached)

## Results

| Model | Answered | Correct | Accuracy | 95% CI | Latency p50 | p95 |
|---|---:|---:|---:|---|---:|---:|
| base-<...> |  |  |  |  |  |  |
| wisentry-<...> |  |  |  |  |  |  |

Per-category and per-language tables: paste from `results/REPORT.md`.

## What improved / what did not

- Biggest gains vs base: <category + points>
- Weakest categories: <category + score + example failure>
- Romanized Indic: <score> · Native Indic: <score> · Code: <score> ·
  Doc abstention: <score>

## Honest limits

- Author-labelled held-out set (235 tasks); not a general intelligence score.
- Small per-language samples (1–11 tasks); treat language scores as signals.
- <Any caveat: endpoint errors, fallback answers, partial run, etc.>

## One-line claim allowed from this report

"WiseNtry <version> scored <X>% vs <Y>% for its base model on the WiseNtry Public
Benchmark v<version> (235 held-out Indic/math/code/document tasks, reproducible
in the repo's benchmark/ folder)."
