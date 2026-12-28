# Free Hugging Face models for WiseNtry — candidates

Checked 2026-12-16 against model cards/secondary licence summaries.
**Honest rule:** licence, gated status and exact repo must be re-verified on
the official Hugging Face model card before downloading, training or shipping.
"Free" means open weights / free-tier feasible, not unlimited hosted inference.
Kaggle T4 = 16 GB VRAM per GPU; QLoRA feasible roughly ≤4B text models,
LoRA feasible for SD1.5-class image and ≤2B vision models.

## Text / conversation

| Model | Licence | Size | Kaggle T4 train? | WiseNtry use | Priority |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | Apache-2.0 | 0.8B | Yes QLoRA/full | Fast router, classification, small chat | High |
| Qwen3.5-2B | Apache-2.0 | 2B | Yes QLoRA | Next WiseNtry base candidate | **Highest** |
| Qwen3.5-4B | Apache-2.0 | 4B | Yes QLoRA, slower | Stronger WiseNtry/CodeMind base | High |
| SmolLM3-3B | Apache-2.0 | 3B | Yes QLoRA | Open-recipe chat, weaker Indic | Medium |
| Gemma 4 E2B | Apache-2.0 (verify card; older Gemma used custom terms) | 2.3B effective / 5.1B total | Borderline QLoRA | Multimodal text/image/audio | Medium |
| Ministral 3 3B | Apache-2.0 | ~3.8B incl vision | Yes QLoRA | Vision+chat, JSON/tool use | Medium |
| Phi-4-mini-instruct | MIT | 3.8B | Yes QLoRA | Reasoning/maths, weaker Indic | Medium |
| DeepSeek-R1-Distill-Qwen-1.5B | MIT (Qwen base Apache-2.0) | 1.5B | Yes QLoRA | Reasoning v2 base (already planned) | High |

## Coding

| Model | Licence | Size | T4 train? | Use | Priority |
|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B / 3B Instruct | Apache-2.0 (verify size repo) | 1.5/3B | Yes QLoRA | CodeMind specialised base | **Highest** |
| Qwen3-Coder small variants | Apache-2.0 (verify) | varies | ≤4B yes | CodeMind upgrade | Medium |

## Vision / documents / OCR

| Model | Licence | Size | T4 train? | Use | Priority |
|---|---|---|---|---|---|
| Qwen2.5-VL-3B / Qwen3-VL-2B class | Apache-2.0 (verify exact repo) | 2–3B | LoRA borderline/yes | Screenshot/doc/image QA | High |
| SmolVLM-256M/500M/2.2B | Apache-2.0 (verify) | 0.25–2.2B | Yes | Cheap image caption/QA | Medium |
| Donut | MIT | ~200M | Yes | OCR-free forms/invoices JSON | **Highest for docs** |
| TrOCR base/large | MIT | 334M/558M | Yes | Handwritten/printed line OCR | High |
| GOT-OCR 2.0 | Code Apache-2.0, training data CC BY-NC 4.0 caution | ~580M | Inference yes; train caution | Tables/formulas OCR, verify commercial rights first | Medium, caution |
| LayoutLM v1 | MIT | ~113M | Yes | Layout form understanding | Medium |
| LayoutLMv2/v3, LayoutXLM | CC BY-NC-SA 4.0 non-commercial | ~200M | Technically yes, **do not ship commercially** | Research only | Avoid for product |
| Pix2Struct | Apache-2.0 | ~282M+ | Yes | Document/screenshot parsing | Medium |

## Image generation

| Model | Licence | Size | T4 train? | Use | Priority |
|---|---|---|---|---|---|
| Stable Diffusion 1.5 | CreativeML OpenRAIL-M | ~1.07B total | Yes LoRA (done VisionMind) | Own image LoRA | Done |
| SDXL base | CreativeML OpenRAIL++-M (verify) | ~3.5B UNet | LoRA borderline, slow | Better image quality v2 | Medium |
| FLUX.1-schnell | Apache-2.0 | 12B | **No free train**; provider inference only | Teacher/provider image | Provider only |
| FLUX.1-dev | Non-commercial licence | 12B | No | Avoid commercial | Avoid |

## Embeddings / retrieval

| Model | Licence | Size | T4 train? | Use | Priority |
|---|---|---|---|---|---|
| BAAI/bge-m3 | MIT | ~568M | Yes fine-tune | Multilingual RAG embeddings, 8k context | **Highest** |
| intfloat/multilingual-e5-large | MIT | ~560M | Yes | Multilingual retrieval baseline | High |
| BAAI/bge-small/base/large-en-v1.5 | MIT | 33–335M | Yes | English retrieval | Medium |
| BAAI/bge-reranker-v2-m3 | Apache-2.0 | ~568M | Yes | Rerank retrieved passages | High |

## Speech / translation

| Model | Licence | Size | T4 train? | Use | Priority |
|---|---|---|---|---|---|
| Whisper small/medium/large-v3 | MIT | 244M–1.55B | Yes LoRA/fine-tune small-medium | Voice input, Indic ASR fine-tune | High |
| IndicTrans2 (AI4Bharat) | MIT | 200M distill / 1B | Yes | English↔22 Indian languages translation | **Highest** |
| Indic TTS (AI4Bharat Indic-TTS / MMS-TTS) | **Check per repo — some CC BY-NC / research-only** | varies | Yes if licence allows | Telugu/Indic voice output | Medium, caution |
| MMS (Meta) ASR/TTS | CC BY-NC 4.0 non-commercial caution | varies | Research only | Avoid commercial shipping | Avoid |

## Recommended order for WiseNtry

1. **Qwen3.5-2B** next chat base + **Qwen Coder 3B** CodeMind + **bge-m3** retrieval.
2. **Donut + TrOCR** document/OCR pipeline (MIT, commercial-safe).
3. **IndicTrans2** translation layer + **Whisper** voice.
4. Qwen VL 2B vision QA; SDXL LoRA later; FLUX schnell provider only.
5. Never ship LayoutLMv2/v3, FLUX-dev, MMS commercially without separate licence.

All candidates are registered in `training/model_registry.json` with
status `candidate_not_wired` until licence re-verified and evaluation passes.
Third-party models must always be labelled third-party in the app; only
fine-tuned checkpoints we train/host may be presented as WiseNtry models.
