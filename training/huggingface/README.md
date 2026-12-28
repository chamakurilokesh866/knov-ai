---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: transformers
pipeline_tag: text-generation
language:
  - en
  - de
tags:
  - qlora
  - fine-tuned
  - rag
  - wisentry
  - conversational
---

# WiseNtry-1B

WiseNtry-1B is a fine-tuned language model built by **Lokesh Chamakuri** for
[WiseNtry AI](https://knov-ai-h4cm.onrender.com), a document-grounded AI
assistant that answers with citations and abstains instead of guessing.

> **Honest naming:** "1B" is the product name. The actual base checkpoint is
> **Qwen/Qwen2.5-1.5B-Instruct (1.5B parameters, Apache 2.0)**, fine-tuned
> with QLoRA. It is not trained from scratch and is not a Qwen 3B checkpoint.

## Training

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` (1.5B params, Apache 2.0) |
| Method | QLoRA (4-bit base + LoRA adapters), merged after training |
| Platform | Kaggle GPU T4 x2 (free tier), ~4h 05m |
| Examples | **28,150** = SQuAD v2 20,000 + Dolly 8,000 + CV templates 150 |
| Epochs / max length | 2 / 1024 tokens (3,520 steps, effective batch 16) |
| Loss | 2.77 (step 20) → **0.9998** (step 3,520); average training loss 1.2487 |
| Skipped | GermanQuAD (dataset scripts no longer supported on Kaggle) |
| Artefact | Merged `model.safetensors` (1.61 GB) + tokenizer |

Training notebook: `training/kaggle_finetune_knov_1b.ipynb` in the
[WiseNtry AI repository](https://github.com/chamakurilokesh866/knov-ai).

## Evaluation (small, author-checked)

Post-training spot checks from the training run:

- "How many hours per week can a Werkstudent work during the semester?"
  → "20 hours per week." (grounded answer)
- "What is the population of Tokyo?" (no supporting text)
  → "I don't know. The given text does not provide information about the
  population of Tokyo." (correct abstention)
- German prompt → German answer with citation marker.

These are qualitative spot checks, **not** a benchmark suite. Held-out
evaluation is planned in `docs/EVALUATION_PLAN.md`; no frontier-level
performance is claimed.

## Intended use

- Document-grounded Q&A with citations and abstention (EN/DE).
- General chat, CV/job guidance, and light coding assistance inside WiseNtry AI.
- Served behind an OpenAI-compatible endpoint (see `space/` in the repo);
  the app points at it with `WISENTRY_BASE_URL` / `WISENTRY_MODEL=knov-1b`.

## Limitations

- 1.5B-class model: weaker reasoning, maths, and long-context handling than
  large hosted models; context is practically 4k–8k tokens on free hardware
  (architecture maximum 32,768).
- Can still hallucinate; WiseNtry AI therefore grounds answers in retrieved
  documents, shows citations, and abstains when evidence is missing.
- German coverage is limited in v1 (GermanQuAD was skipped); Indian-language
  training is a planned v3.
- Not for medical, legal, or financial advice without human review.

## Licence

Apache 2.0, inherited from the Qwen2.5 base model. Training data licences:
SQuAD v2 (CC BY-SA 4.0), Dolly (CC BY-SA 3.0). Check dataset licences before
commercial redistribution.
