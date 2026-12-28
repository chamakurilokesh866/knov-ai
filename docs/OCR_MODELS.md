# OCR models for WiseNtry server — research (2026-12-28)

Goal: server-side OCR for Indic scripts + German/English that fits
the current Render Free host (512 MB RAM, LID sidecar already uses
~357 MB idle) and is licence-clean for commercial use.

## Decision

**Ship now: Tesseract 5 in the Docker image** (this patch).
Code in `rag/taskflow.py` already called a server `tesseract`
binary when present, but the image never installed one, so live
OCR was browser-only (Tesseract.js). The Dockerfile now installs
`tesseract-ocr` + deu/hin/mar/san/tel/tam/kan/mal/ben/asm/guj/
pan/ori/urd data (`WISENTRY_OCR=0` to skip). Apache-2.0 engine and
data, low RAM, no model download at runtime, health reports
`ocr: server+browser` and `server_ocr_languages`.

Language choice matters: Indic runs single-language (Telugu
letters 90.3% tel-only vs 80.5% tel+eng on 29 scanned pages);
German/English run `deu+eng`. Images are grayscaled and upscaled
toward 300 DPI before OCR (`--oem 1 --psm 3`).

**Accuracy upgrade path: PP-OCRv5 mobile via ONNX (RapidOCR).**
Separate 7.5 MB recognizers for Devanagari (hi/mr/sa), Telugu,
Tamil and Latin (de/en), Apache-2.0 models and code, ONNX Runtime
MIT. Reported recognition accuracy: te 87.65, ta 94.2,
devanagari 84.96 (PaddleOCR model list). Needs a RAM check beside
the LID sidecar before enabling on Render Free; benchmark first
with `training/drafts/ocr_benchmark_models.ipynb`. Missing
scripts vs Tesseract: kn/ml/bn/gu/pa/or/ur/as have no PP-OCRv5
mobile recognizer, so Tesseract stays as the wide-coverage base
and PP-OCRv5 would be routed per script (te/ta/hi/mr/de/en).

**Paid accuracy option (third-party, labelled): Sarvam Vision
Parse API** — 22 Indian languages + English, no German,
₹0.50/page. Only with explicit budget approval; user said no
paying. Indic OCR by Bodhan AI/AI4Bharat (22 languages, ₹0.20/page
API, open weights ~0.8B) is under the Indic Open Model License
v1.0 — read its terms before commercial self-hosting; too heavy
for Render Free anyway (Q8 GGUF recognizer alone 831 MB).

## Compared

| Engine | Licence | Indic | German | Size/RAM | Verdict |
|---|---|---|---|---|---|
| Tesseract 5 + tessdata | Apache-2.0 | all WiseNtry scripts | yes | tens of MB, low RAM | **ship now** |
| PP-OCRv5 mobile (RapidOCR ONNX) | Apache-2.0 / MIT runtime | te/ta/devanagari only | latin yes | 7.5 MB/recognizer + det | benchmark, route per script |
| EasyOCR | Apache-2.0 | hi/mr/ta/te/kn/bn/as/ur | yes | PyTorch, heavy | no — RAM |
| docTR | Apache-2.0 | Latin vocab only | yes | PyTorch | no — no Indic |
| Surya | GPL code, CC-BY-NC-SA weights (waiver <$5M) | 90+ langs | yes | torch, heavy | no — licence + RAM |
| TrOCR / Donut | MIT | English/receipts | partial | line/receipt only | notebooks exist, niche |
| Sarvam Vision API | proprietary API | 22 Indian + en | no | ₹0.50/page | paid option only |
| Indic OCR (Bodhan/AI4Bharat) | Indic Open Model License v1.0 | 22 Indian + en | no | ~0.8B weights | check licence, GPU host |

## Benchmark before claiming accuracy

`training/drafts/ocr_benchmark_models.ipynb` renders synthetic
te/hi/ta/de/en documents (clean + noisy), runs Tesseract and
PP-OCRv5 ONNX, and reports CER/WER + field (date/amount)
accuracy per language. Synthetic scores are a smoke comparison,
not real-world accuracy; add real scanned samples before any
public claim. Existing field-extraction benchmark:
`docs/OCR_BENCHMARK.md`.
