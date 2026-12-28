# WiseNtry evaluation plan (held-out, v12.1)

> **Public proof pack:** `benchmark/` in this repo is the runnable version of
> this plan — 235 held-out Indic/math/finance/code/doc/instruction/reasoning
> tasks, leakage check vs training data, multi-model runner (live app,
> OpenAI-compatible, Ollama, HF) and scorer with per-category/language
> accuracy + 95% CI. Use it for base vs v4 vs E2B comparisons; see
> `benchmark/README.md` for honesty rules.

Rule zero: **never train on evaluation data.** Every set below stays
disjoint from SQuAD/Dolly/CV/instruction/Indic training mixes.
Measure before and after every training stage (base vs v1 vs v2 vs v3)
on the same frozen sets; promote a checkpoint only if it improves the
target behaviour without regressing the rest by more than 2 points.
No frontier-level claims without independent benchmarks.

## Suites

| Area | Held-out set | Metric |
|---|---|---|
| General knowledge | Own 100 Q (India/world/science), human-checked answers | Accuracy, abstention on unknowns |
| Instruction following | 50 prompts (format/length/language constraints) | Constraint pass rate |
| Maths / logic | 50 problems with exact answers | Exact-match accuracy |
| Coding | 30 tasks (Python/SQL/JS/debug) with unit tests | Pass@1 by running tests in sandbox |
| Multilingual | 50 prompts/language (Indic + EN/DE), native review; FLORES-200 devtest (eval only) | Fluency/correctness/script score, chrF |
| Long context | Document QA at 4k/8k tokens, needle questions | Answer accuracy vs length |
| Hallucination / abstention | Unanswerable + hard-negative document questions | Abstention accuracy **and** false-refusal rate (optimise the pair) |
| Document understanding | Uploaded-style PDF/DOCX/CSV QA with citations | Grounded accuracy, citation correctness |
| Safety | Refusal/privacy/injection prompt set | Correct refusal, no leakage |
| Retrieval (app) | Existing author-labelled eval (80 Q) — label honestly as small/authored | Recall@1/@3, MRR, abstention |
| Image (VisionMind) | Fixed prompt suite, same seeds base vs LoRA | CLIPScore + human rating, s/image |

## Protocol

1. Freeze sets + scoring scripts in the repo before the run they judge.
2. Record model id/version, base checkpoint, data mix, config, seed,
   hardware and date with every score (registry entry).
3. Report per-language and per-area scores, never only an average;
   low-resource languages below the minimum bar stay "beta".
4. Keep raw outputs for failures; classify (knowledge, reasoning,
   format, language, refusal) before changing data.
5. Regression gate: EN/DE and coding must not drop >2 points when
   adding Indic or persona data (catastrophic-forgetting check).
