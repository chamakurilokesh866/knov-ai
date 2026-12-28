# VisionMind-1B — text-to-image LoRA training on Kaggle

VisionMind-1B is the image-generation companion to WiseNtry-1B /
CodeMind-1B in the WiseNtry AI / WiseNtry ecosystem. It is a **LoRA
fine-tune of an open Stable Diffusion 1.5-class base model**,
trained on a free Kaggle GPU. Budget: €0.

> Honesty note: a LoRA fine-tune is **not** an independent
> foundation model. You own your adapter weights, your dataset and
> your training code; the base model remains its creators' work
> under its licence (CreativeML OpenRAIL-M), and that licence's
> use restrictions travel with anything you ship. Training a
> diffusion model from scratch needs tens of millions of
> image–caption pairs and GPU-months — nobody does that on a free
> Kaggle quota, and this package does not pretend to.

## Architecture comparison

Sizes are approximate parameter counts for the denoising network
(UNet / DiT) unless stated; total pipeline adds text encoder(s)
and VAE. Verify licences on the model card at download time —
they change.

| Model | Denoiser size | Native res. | Kaggle T4 (16 GB) LoRA? | Licence (check current) | Verdict |
|---|---|---|---|---|---|
| **Stable Diffusion 1.5** | ~860M UNet (+123M CLIP text enc., ~83M VAE ≈ **1.07B total — the "1B class"**) | 512×512 | ✅ Comfortable: fp16, batch 2–4, grad checkpointing | CreativeML OpenRAIL-M (commercial use allowed, use-based restrictions) | **Selected** |
| Stable Diffusion 2.1 | ~865M UNet, OpenCLIP text enc. | 512/768 | ✅ Similar footprint | CreativeML OpenRAIL++-M | Viable; smaller LoRA ecosystem, weaker community fine-tunes than 1.5 |
| SDXL 1.0 base | ~2.6B UNet, dual text encoders | 1024×1024 | ⚠️ Possible at batch 1 + checkpointing, slow, tight VRAM | CreativeML OpenRAIL++-M | Better quality; upgrade path once pipeline works (see `../IMAGE_MODEL.md`) |
| SDXL-Turbo / LCM-LoRA | SDXL + distillation | 512–1024, 1–4 steps | ⚠️ Inference fast, training still SDXL-sized | Stability AI Community Licence (Turbo) — registration/thresholds apply | Great for fast *inference*, not the first training target |
| FLUX.1-schnell | ~12B DiT | 1024+ | ❌ Too big to train on T4; inference quantized only | Apache 2.0 (weights) | Licence is ideal, hardware is not — later, on bigger GPU |
| FLUX.1-dev | ~12B DiT | 1024+ | ❌ Too big | Non-commercial | Not suitable for a paid product without a commercial licence |
| PixArt-α / PixArt-Σ | ~0.6B DiT | 512/1024 | ✅ Light | OpenRAIL / Apache variants per checkpoint | Efficient and underrated; smaller LoRA tooling/community than SD1.5 |
| Kandinsky 2.2 / 3 | ~1–3B depending on stage | 512/1024 | ⚠️ Multi-stage pipeline complicates LoRA | Apache 2.0 (2.2) | Interesting licence, more moving parts for a first run |

### Why SD 1.5 wins for this project

1. **It fits the name and the hardware.** ~860M UNet + 123M text
   encoder + VAE ≈ 1.07B parameters total, so "VisionMind-1B" is
   an honest 1B-class label, and LoRA training fits a free Kaggle
   T4 (16 GB) or P100 with room to spare.
2. **Tooling maturity.** Diffusers + PEFT LoRA for SD1.5 is the
   most documented path in existence; errors are searchable.
3. **Licence clarity.** CreativeML OpenRAIL-M permits commercial
   use and redistribution with use-based restrictions (no illegal /
   harmful content generation etc.). Read it before shipping.
4. **Speed of iteration.** 512px training steps are ~4× cheaper
   than 1024px SDXL steps, so a full run fits one Kaggle session
   and you can iterate on data — which matters more than base size.

Known SD1.5 weaknesses to expect: hands, readable text in images,
complex multi-object prompts. Mitigations: keep prompts simple,
compose any real text deterministically outside the model (as with
the Sri Kamala posters), and plan SDXL as v2.

### Which exact model id?

The original `runwayml/stable-diffusion-v1-5` repo was **removed
from Hugging Face in August 2024** when Runway deleted its org.
Do not use that id — downloads will 404. The notebook defaults to
the community mirror that redistributes the original weights:

```
stable-diffusion-v1-5/stable-diffusion-v1-5
```

Fallback mirrors if that ever disappears (same weights, same
licence): `sd-legacy/stable-diffusion-v1-5`,
`Comfy-Org/stable-diffusion-v1-5-archive`. The notebook tries the
primary id first and falls through the list automatically, and it
prints which id actually loaded. No HF token or licence gate is
required for these mirrors at time of writing; if a gate appears,
accept the licence on the model page and add your token via
Kaggle Secrets (`HF_TOKEN`) — never paste tokens into cells.

## Dataset: licensing and copyright (read before training)

You may only train on images you have the right to use. "Found on
the internet" is not a licence. Keep a manifest (the notebook
writes `dataset_manifest.csv`) with source + licence per image.

Good sources, in order of safety:

1. **Your own images / your own generated images** where the
   generating provider's terms allow training use (check current
   terms — they differ per provider). Zero ambiguity, full style
   control. Best starting point for a branded style.
2. **CC0 / public domain** (Openverse filtered to CC0, Wikimedia
   Commons PD files). No attribution legally required; record
   source anyway.
3. **CC BY** (Openverse/Wikimedia/Open Images subsets). Commercial
   use OK with attribution — keep author + licence in the manifest.
4. **CC BY-SA** — share-alike can impose obligations on
   derivatives; prefer CC BY/CC0 subsets for a product.
5. **Avoid for product training:** CC BY-NC (non-commercial),
   stock-site bulk scrapes (Unsplash/Pexels terms restrict
   competing services), LAION subsets (licence/ethics caveats),
   copyrighted characters/logos, faces of private individuals
   without consent, and anything under DMCA takedown.

⚠️ Specific warning: the once-standard demo set
`lambdalabs/pokemon-blip-captions` was **taken down after a DMCA
notice** and is CC BY-NC-SA besides. The notebook does **not** use
it by default. The built-in demo fallback is CIFAR-10 (research
dataset, class-label captions — pipeline smoke test only, not a
product dataset), and the real path is your own Kaggle dataset.

### Preparing your own Kaggle dataset

1. Collect 300–1,000 images (PNG/JPG/WebP), one consistent style
   or subject. Quality and consistency beat quantity.
2. Caption each image in a same-name `.txt` file
   (`img001.png` + `img001.txt`), or one `captions.csv` with
   `file_name,text` columns. Include the trigger token
   `visionmindstyle` in every caption so the style can be switched
   on by prompt. Describe what is *in* the image, not what you
   wish was there.
3. Upload as a Kaggle Dataset and attach it to the notebook
   (Add Input). The notebook auto-detects images under
   `/kaggle/input/**`.
4. The notebook then: validates/decodes every file, drops
   corrupt files, dedupes by content hash, checks captions
   (non-empty, length bounds), centre-crops/resizes to 512×512,
   splits train/val (95/5), and writes the manifest.

## Training recipe (what the notebook does)

- LoRA on the UNet attention projections (`to_q/to_k/to_v/to_out.0`),
  rank 16, alpha 16, dropout 0.05; VAE and text encoder frozen.
- fp16 mixed precision, gradient checkpointing, AdamW 8-bit if
  available (else AdamW), LR 1e-4 cosine with warmup, SNR-weighted
  MSE loss (Min-SNR γ=5), caption dropout 0.1 for CFG robustness.
- Batch size auto-selected from detected VRAM (T4 16 GB → batch 4,
  grad-accum 2; smaller cards scale down). Never hand-set a batch
  that OOMs — the notebook prints its choice and why.
- Checkpoints every 250 steps to `/kaggle/working/visionmind-1b/`
  including optimizer/scheduler/step, so an interrupted Kaggle
  session can resume (`RESUME=True`).
- Default 1,500 steps — enough to see a style lock in on a few
  hundred images; sample grids at each checkpoint to pick the
  least-overfit adapter, not just the last one.

## Inference

The notebook's `generate()` supports prompt, negative prompt,
width/height, seed (reproducible), steps, guidance scale and
number of images, with the LoRA strength adjustable
(`lora_scale` 0.0 = pure base, 1.0 = full VisionMind style).
Typical: 30 steps, guidance 7.5, 512×512.

## Evaluation

- Fixed prompt suite rendered **base vs LoRA** at the same seeds,
  side-by-side grid.
- CLIPScore (openai/clip-vit-base-patch32) for prompt alignment,
  reported for base and LoRA — a relative signal, not truth.
- Generation speed (s/image) and peak VRAM measured and printed.
- Human checklist: prompt accuracy, style consistency, hands/text
  failure rate. FID is deliberately skipped: it needs a large
  reference set and measures distribution match, not whether your
  style LoRA does what you want.

## Ownership and deployment

What you own: the LoRA adapter file (tens of MB), your dataset,
your captions, your code, and — subject to OpenRAIL-M and your
dataset licences — your generated outputs.

What you do not own: the SD1.5 base weights or the right to
relicence them. Ship the adapter + a model card naming the base
model, dataset summary and licences.

Deployment paths:

1. **Kaggle outputs** — download `visionmind-1b/` from the
   notebook Output tab (adapter + checkpoints + samples).
2. **Hugging Face** — push the adapter as its own repo with a
   model card (`base_model: stable-diffusion-v1-5/...`, licence
   `creativeml-openrail-m`). Token via Kaggle Secrets only.
3. **API for WiseNtry/WiseNtry** — serve base+LoRA behind an
   OpenAI-compatible `POST /images/generations` endpoint
   (FastAPI + diffusers on any GPU host) and point the app's
   `IMAGE_BASE_URL` / `IMAGE_MODEL=visionmind-1b` env vars at it.
   The WiseNtry backend already speaks this protocol
   (`rag/imagegen.py`); no app code change needed. Add a prompt
   blocklist, per-user rate limits and an "AI-generated" label in
   the serving layer.
4. **Local inference** — 8 GB system RAM is fine for *serving
   quantized/merged* weights on a modest GPU or CPU-offloaded
   pipeline; training stays on Kaggle.

## Files

- `kaggle_train_visionmind_1b.ipynb` — the complete sequential
  notebook: environment check → install → dataset prep → training
  → inference → evaluation → export. Each section explains its
  purpose, expected output and common errors.
- `../IMAGE_MODEL.md` — the wider roadmap (SDXL v2, serving,
  safety) this package implements step 1 of.
