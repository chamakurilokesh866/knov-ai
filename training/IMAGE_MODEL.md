# WiseNtry image model — diffusion LoRA roadmap

Status: **roadmap only — nothing here is trained yet.** Today,
"generate an image of X" calls an OpenAI-compatible images endpoint
configured purely by server environment variables
(`IMAGE_API_KEY`, `IMAGE_BASE_URL`, `IMAGE_MODEL`, `IMAGE_SIZE` —
see `rag/imagegen.py`). When no key is configured the app says so
honestly and shows retrieved pictures labelled as retrieved.

This document is the plan for a future own image model (a LoRA
fine-tune of an open diffusion model), mirroring how
`training/` already handles the WiseNtry-1B text model. The end
state is the same integration point: serve the fine-tuned model
behind an OpenAI-compatible `POST /images/generations` endpoint and
point `IMAGE_BASE_URL` at it — no app code change.

## Why LoRA, not training from scratch

Training a diffusion model from scratch needs tens of millions of
image–caption pairs and GPU-months. A LoRA adapter on a pretrained
open model needs only hundreds–thousands of curated pairs and a few
GPU-hours, and it specialises the model (WiseNtry's visual style,
Berlin/student-life subjects, poster-like illustrations) instead of
re-teaching it what a cat is. Same reasoning as the text side:
fine-tune a ~1B open model, don't pretend to pretrain one.

## Base model candidates (verify licence before any use)

Licences change; check the model card at download time and record
the exact licence text/version in the training repo.

| Model | Notes | Licence (check current) |
|---|---|---|
| Stable Diffusion XL (SDXL) 1.0 | Mature LoRA tooling (diffusers, kohya), runs on T4-class GPUs at 1024px with fp16 | CreativeML OpenRAIL++-M — usable with use-based restrictions |
| FLUX.1-schnell | Fast (few steps), strong prompt following; heavier | Apache 2.0 (weights) |
| FLUX.1-dev | Best quality of the three | Non-commercial licence — **not** suitable if WiseNtry becomes a paid product |
| SD 1.5 / SD 2.1 | Lightest, huge LoRA ecosystem, weaker hands/text | OpenRAIL variants |

Default plan: **SDXL** first (tooling + licence clarity), evaluate
FLUX.1-schnell if quality/latency demands it. Avoid FLUX.1-dev for
anything commercial unless a commercial licence is obtained.

## Datasets (licence-first)

Only train on images whose licence permits it, and keep a dataset
manifest (source URL, licence, attribution) per image.

- **Own/generated set (preferred start):** images generated with a
  provider whose terms allow using outputs for training (check the
  provider's current terms — they differ), plus the project's own
  posters/banners. Fully controlled style, zero licence ambiguity.
- **Wikimedia Commons** — CC BY / CC BY-SA / public domain per file;
  record licence + author per image; share-alike obligations apply
  to derivatives, so prefer CC BY / PD subsets.
- **Openverse** (api.openverse.org) — aggregates CC images; filter
  to CC0 / CC BY and keep attribution metadata.
- **COCO** — annotations CC BY 4.0; images are Flickr photos under
  varied licences, so COCO is safest for research/eval, not as a
  commercial training set without per-image checks.
- **Open Images** — CC BY 2.0 images; large, needs subsetting.
- **Unsplash / Pexels** — their licences allow use of the photos
  but restrict building competing stock services and have API terms;
  do not bulk-scrape for training without reading current terms.
- **LAION subsets** — research datasets with known licence/ethics
  caveats; avoid for a product-facing model.

Captioning: write captions by hand for a small style set (best
signal per image), or auto-caption with an open vision model
(e.g. BLIP-2 / a small VLM — check its licence too) and manually
review. Captions should include a rare trigger token for the style
(e.g. `wisentrystyle`) so the LoRA can be switched on by prompt.

Target v1 dataset: 300–1,000 images, 1024×1024 (or bucketed
aspect ratios), deduplicated, no faces of private individuals, no
copyrighted characters/logos.

## Training plan (Kaggle)

Same pattern as `training/kaggle_finetune_knov_1b.ipynb`:
a committed notebook the owner runs on a free Kaggle GPU
(T4/P100, ~30 GPU-hours/week quota), because the server itself has
no GPU.

1. Environment: `diffusers`, `transformers`, `accelerate`, `peft`
   (or kohya_ss sd-scripts). Pin versions in the notebook.
2. Config (starting point, SDXL LoRA):
   - rank 16–32, alpha = rank/2, learning rate 1e-4 (cosine),
   - batch 1–2 with gradient accumulation, fp16/bf16,
   - 1,500–3,000 steps for ~500 images, checkpoint every 250,
   - caption dropout ~0.1, trigger token in every caption.
3. Expect a few hours per run on a T4; keep checkpoints + sample
   grids per checkpoint to pick the least-overfit one.
4. Output: LoRA `.safetensors` (tens of MB) + a model card stating
   base model, dataset manifest summary, licences, limitations.

## Evaluation

- Fixed prompt suite (50 prompts: Berlin scenes, student life,
  data-science illustrations, poster style, hard cases like hands
  and text) rendered base-vs-LoRA at each checkpoint.
- Human rating first (the owner picks), optionally CLIPScore for
  prompt alignment. FID needs a reference set and mostly measures
  distribution match — secondary for a style LoRA.
- Safety check: refusal/blocklist behaviour for disallowed prompts
  lives in the serving layer, not the LoRA.

## Serving

- Cheapest: keep using a hosted OpenAI-compatible provider via
  `IMAGE_*` env vars (current state).
- Own endpoint: a small FastAPI/diffusers service on a GPU host
  exposing `POST /images/generations {model, prompt, n, size}` ->
  `{data: [{b64_json}]}` and set `IMAGE_BASE_URL` to it. The app
  already parses both `url` and `b64_json` responses.
- Add prompt blocklist, per-user rate limits (the ask bucket
  already applies), and a visible "AI-generated" label (the API
  already returns `generated: true`).

## Roadmap

1. **Now:** hosted provider via env vars; honest not-configured
   fallback to labelled retrieved images. ✅ (v6 backend)
2. Curate the v1 style dataset + manifest (licences recorded).
3. Kaggle LoRA notebook for SDXL; train, evaluate checkpoints.
4. Publish LoRA + model card (Hugging Face), honest scope notes.
5. Optional GPU serving endpoint behind `IMAGE_BASE_URL`.
6. Only then consider larger datasets / FLUX-schnell / product
   integration (e.g. generated poster art for Sri Kamala Hospital,
   with text still composed deterministically — never by the
   diffusion model).
