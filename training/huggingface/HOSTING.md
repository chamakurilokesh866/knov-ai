# Hosting WiseNtry-1B on Hugging Face (€0 route)

## What you need (only you can do these)

1. A Hugging Face account: https://huggingface.co/join
2. A **write** access token: https://huggingface.co/settings/tokens
   (keep it secret; use it via the `HF_TOKEN` environment variable only)
3. The merged checkpoint: download the Kaggle output folder `knov-1b/`
   from https://www.kaggle.com/code/chamakurilokesh/knov-1b-finetune/output
   (`model.safetensors` 1.61 GB + tokenizer files; checkpoints not needed)

## Upload model + Space

```bash
pip install huggingface_hub
HF_TOKEN=hf_... python training/huggingface/upload_model.py \
    --username <your-hf-username> \
    --model-dir /path/to/knov-1b \
    --space
```

This creates `<username>/knov-1b` (model, with the model card in
`README.md`) and a Docker Space from `space/` serving an
OpenAI-compatible API.

## Configure the Space

In the Space settings, add variable `MODEL_ID=<username>/knov-1b`.
Add secret `SPACE_API_KEY=<invent a long random value>` to protect the
endpoint (recommended), and `HF_TOKEN` only if the model repo is private.

Free CPU hardware runs a 1.5B model slowly (tens of seconds per answer);
it proves the pipeline at €0. GPU Spaces / paid inference are the upgrade
path for interactive speed. Free Spaces also sleep when idle.

## Connect WiseNtry AI (Render environment, never in chat/UI)

```
WISENTRY_BASE_URL=https://<username>-knov-1b.hf.space/v1
WISENTRY_MODEL=knov-1b
WISENTRY_API_KEY=<same value as SPACE_API_KEY>
```

The app already prefers `WISENTRY_*` over external providers, so your own
model answers first and NVIDIA/OpenAI remain disclosed fallbacks.
Verify with `GET /api/health` (`own_model: true`) and a live chat question.
