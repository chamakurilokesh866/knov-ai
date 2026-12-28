# Draft Kaggle notebooks — priority HF models

All drafts: `RUN=False` default, licence must be re-verified on official HF card, dataset placeholders, held-out eval, HF push optional via Kaggle Secret `HF_TOKEN` only (never paste tokens). Do not run until GPU quota + data ready. See `docs/HF_FREE_MODELS.md`.

| Notebook | Model | Purpose |
|---|---|---|
| `qwen35_2b_chat_sft.ipynb` | Qwen/Qwen3.5-2B | Qwen3.5-2B chat SFT (WiseNtry next base) |
| `qwen_coder_codemind.ipynb` | Qwen/Qwen2.5-Coder-3B-Instruct | Qwen Coder CodeMind SFT |
| `bge_m3_embeddings.ipynb` | BAAI/bge-m3 | bge-m3 embeddings fine-tune (retrieval) |
| `donut_ocr.ipynb` | naver-clova-ix/donut-base | Donut document OCR fine-tune |
| `trocr.ipynb` | microsoft/trocr-base-handwritten | TrOCR line OCR fine-tune |
| `indictrans2.ipynb` | ai4bharat/indictrans2-en-indic-dist-200M | IndicTrans2 translation fine-tune |
| `whisper.ipynb` | openai/whisper-small | Whisper ASR fine-tune |
| `smolvlm_qwenvl.ipynb` | HuggingFaceTB/SmolVLM-256M-Instruct (alt Qwen/Qwen2.5-VL-3B-Instruct) | SmolVLM / QwenVL vision fine-tune |
| `sdxl_visionmind_lora.ipynb` | stabilityai/stable-diffusion-xl-base-1.0 | SDXL VisionMind LoRA |
| `whisper_large_turbo.ipynb` | openai/whisper-large-v3-turbo | Whisper large ASR FLEURS WER/CER |
| `kokoro_voice.ipynb` | hexgrad/Kokoro-82M | Kokoro voicepack fine-tune/eval |
| `flux_schnell_lora.ipynb` | black-forest-labs/FLUX.1-schnell | FLUX schnell LoRA + sample grid |

Order: chat SFT -> CodeMind -> embeddings -> OCR/documents -> translation/voice -> vision -> SDXL LoRA (slowest on T4).
