# WiseNtry-1B — fine-tuning package

This folder is a **ready-to-run fine-tuning package** for producing a real
~1B-parameter model named **WiseNtry-1B**.

> **Honest status:** the shipped WiseNtry AI app does **not** currently contain
> a trained 1B-parameter neural model. Today "WiseNtry-1B" in the app is our
> trained retrieval + calibration artefact (`data/model/knov-1b.json`) plus
> server-side AI generation. This package is how you train the actual
> 1B-parameter version; once hosted, the app uses it via environment
> variables (see *Backend integration* below) with no code changes.

## Why fine-tune instead of training from scratch?

Training a 1B-parameter language model **from scratch** (random weights) needs
roughly a trillion training tokens and large GPU clusters running for weeks —
far beyond free Kaggle/Colab GPUs, and the result would still be worse than
existing open models. Nobody sensible does this for a 1B product model.

The practical, industry-standard route is **fine-tuning an open ~1B base
model** on your datasets with LoRA/QLoRA. The base model already knows
language and world knowledge; fine-tuning teaches it *your* behaviour:
grounded answers from documents, citations, CV guidance, EN/DE answers, and
saying "I don't know" when the document doesn't contain the answer. The
resulting fine-tuned model is legitimately yours to name **WiseNtry-1B**
(subject to the base model's licence — see below).

## Base model options

| Base model | Params | Licence | Notes |
|---|---|---|---|
| `meta-llama/Llama-3.2-1B-Instruct` | 1B | Llama Community Licence, **gated** (accept terms on Hugging Face first) | Best-known 1B instruct model; needs HF token + licence acceptance |
| `google/gemma-3-1b-it` | 1B | Gemma Terms of Use, **gated** | Strong multilingual (good DE); accept terms first |
| `Qwen/Qwen2.5-1.5B-Instruct` | 1.5B | Apache 2.0 | No gate, very permissive licence, strong EN/DE; slightly over 1B |
| `Qwen/Qwen2.5-0.5B-Instruct` | 0.5B | Apache 2.0 | Fastest to train on free GPU; weaker answers |

Default in the notebook: `Qwen/Qwen2.5-1.5B-Instruct` (no licence gate, so it
runs immediately). Switch `BASE_MODEL` to Llama-3.2-1B or Gemma-3-1B after
accepting their licences if you want exactly 1B.

## Datasets ("full of datasets")

| Dataset | Where | Size | Licence | What it teaches WiseNtry-1B |
|---|---|---|---|---|
| SQuAD (incl. unanswerable questions) | Kaggle `ruhulaminsharif/squad-dataset`, or HF `rajpurkar/squad_v2` | ~150k QA | CC BY-SA 4.0 | Grounded QA from a passage + **abstention** ("I don't know") on unanswerable questions |
| Dolly-15k instruction data | HF `databricks/databricks-dolly-15k` | 15k | CC BY-SA 3.0 | General instruction following, summarisation, brainstorming |
| GermanQuAD | HF `deepset/germanquad` | ~13k QA | CC BY 4.0 | German grounded QA (EN/DE bilingual behaviour) |
| Resume dataset | Kaggle `snehaanbhawal/resume-dataset` | ~2.5k resumes | Check Kaggle page | CV structure/skills — used to build CV-guidance examples |
| WiseNtry sample QA | This repo `data/datasets/world_qa.jsonl` | ~40 QA | MIT (this repo) | World/Berlin/CV answers in WiseNtry's voice |
| WiseNtry corpus | This repo `data/corpus/*.md` | 14 docs | MIT (this repo) | Berlin/Germany/world facts as grounded passages |

Kaggle downloads need a free Kaggle account + API token (`kaggle.json`); the
notebook shows both the Kaggle route and Hugging Face fallbacks that need no
Kaggle account. Respect each dataset's licence, especially share-alike
(CC BY-SA) attribution if you publish the fine-tuned model.

## How to run (Kaggle free GPU)

1. Kaggle → **Create → New Notebook**, Settings → Accelerator **GPU T4 x2**
   (or P100), Internet **On**.
2. Upload `kaggle_finetune_knov_1b.ipynb` from this folder
   (File → Import Notebook), or copy its cells.
3. Optional: add your Kaggle/HF tokens via Kaggle **Add-ons → Secrets**
   (`HF_TOKEN` only needed for gated models / pushing to Hugging Face).
4. Run all cells. QLoRA (4-bit base + LoRA adapters) fits a 1–1.5B model on
   a free T4; expect roughly 1–3 hours for the default dataset mix/epochs.
5. The notebook merges the LoRA adapter, saves `knov-1b/`, runs an
   evaluation cell (grounded QA + abstention checks), and shows how to push
   to Hugging Face and/or export GGUF for Ollama.

Local alternative: any NVIDIA GPU with ≥8 GB VRAM, same notebook.

## Backend integration (after training)

Host the fine-tuned model behind an OpenAI-compatible endpoint, then point
WiseNtry's server at it — **environment variables only, never a key in the
browser**:

| Hosting | How | Env vars on Render (knov-ai service) |
|---|---|---|
| Hugging Face Inference / dedicated endpoint | Push model to HF, create Inference Endpoint | `LLM_BASE_URL=https://<endpoint>/v1`, `LLM_MODEL=knov-1b`, `LLM_API_KEY=<hf token>` |
| Ollama (own server/VPS) | Convert to GGUF, `ollama create knov-1b`, serve | `LLM_BASE_URL=https://<your-host>/v1`, `LLM_MODEL=knov-1b` |
| vLLM (GPU server) | `vllm serve <model> --served-model-name knov-1b` | `LLM_BASE_URL=https://<your-host>/v1`, `LLM_MODEL=knov-1b`, `LLM_API_KEY=<key if set>` |

The app already supports `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`
(and `NVIDIA_*` / `OPENAI_*`); retrieval, citations and abstention stay in
WiseNtry, the fine-tuned model only generates the grounded answer text.
Until then, the app runs on the retrieval artefact + server AI provider.
