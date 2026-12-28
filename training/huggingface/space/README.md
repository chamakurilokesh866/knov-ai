---
title: WiseNtry-1B
emoji: 🧠
colorFrom: teal
colorTo: indigo
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
license: apache-2.0
---

# WiseNtry-1B Space

Gradio chat UI + OpenAI-compatible serving endpoint for WiseNtry-1B
(Qwen/Qwen2.5-1.5B-Instruct, QLoRA fine-tuned on 28,150 examples).

**ZeroGPU:** this Space uses the Gradio SDK (not Docker) so it can run
on free ZeroGPU hardware — select ZeroGPU in Space settings. The app
imports `spaces`, decorates generation with `@spaces.GPU(duration=180)`,
and serves the chat UI through the Gradio queue, which is how ZeroGPU
allocates the GPU. The FastAPI routes are mounted alongside:
`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`
(streaming supported). On ZeroGPU, prefer the Gradio UI/API
(`/gradio_api/`) for guaranteed GPU allocation; the `/v1` route is
best on CPU or dedicated-GPU hardware.

Set Space variables/secrets: `MODEL_ID` (required, your model repo),
`HF_TOKEN` (only for a private model repo), `SPACE_API_KEY` (optional
bearer key for the `/v1` API).
