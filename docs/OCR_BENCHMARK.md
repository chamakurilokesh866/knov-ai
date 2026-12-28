# OCR benchmark — per-language field extraction

Suggested in review of the WiseNtry AI launch post: a small labelled
set of sample documents per language, checking dates and amounts
field by field, with extraction accuracy reported **separately for
Telugu, Hindi and German** (plus English) instead of one overall
score — so a language-specific regression is visible instead of
being averaged away.

## What is measured

Given OCR **output text** for a labelled document, can the two fields
downstream answers depend on be extracted correctly?

- **Date** — normalised to ISO `YYYY-MM-DD`. Numeric day-first
  (`15.01.2026`, `03/02/2026`, `03-02-2026`), ISO, and month-name
  dates in English, German, Hindi (Devanagari) and Telugu are
  recognised, including native-script digits and ordinals
  (`15th January 2026`, umlaut-lost `3. Marz 2026`). Two-digit
  years are accepted (`15/01/26`, `15 Jan '26`) with a pivot of 50:
  `00`–`49` are 2000s, `50`–`99` are 1900s (`03.02.99` →
  `1999-02-03`). Invalid calendar dates are ignored, never guessed.
- **Amount** — value **and** currency, only when anchored to a
  currency symbol/code/word (₹/Rs/INR/rupees/రూ./रुपये, €/EUR,
  $/USD, £/GBP), so invoice numbers and quantities do not count as
  money. German `1.234,56 €`, Indian `₹1,23,456.78` and `₹12,500`
  formats are parsed, as are space thousand groups (`₹12 500`,
  `₹1 23 456`), a trailing `/-` (`Rs.12,500/-`), scale words
  (`₹2.5 lakh`, `₹1.2 crore`, `50 thousand rupees`,
  `रुपये 2.5 लाख`, `రూ. 2.5 లక్షలు`, `1,5 Tausend Euro`) and English
  word amounts (`Rupees two lakh fifty thousand only`). A bare
  `2.5 lakh` with no currency anchor is not counted as money.

Per language the report gives documents, date accuracy, amount
accuracy, field accuracy and exact-document rate. The overall row is
secondary by design.

## OCR noise normalisation

Extraction first runs `normalize_ocr_text`
(`rag/ocr_benchmark.py`), which is deliberately conservative —
words are never rewritten:

- **Digit scripts** — Devanagari, Bengali, Gurmukhi (Punjabi),
  Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam, Arabic-Indic
  (Urdu) and fullwidth digits all become ASCII.
- **Confusion repair, numeric contexts only** — `l5/O1/2O26` →
  `15/01/2026`, `₹l2,5OO` → `₹12,500`, `₹lOO` → `₹100`,
  `January l5, 2026` → `January 15, 2026`. A token must bear digits
  (or a currency/month anchor) to be touched; weaker look-alikes
  (S→5, B→8, …) need a separator plus three real digits or a
  currency marker. Ordinary words and short codes (`loss`, `B2B`,
  `S3`, `O2`) are left exactly as they are.
- **Broken spacing** — `15 . 01 . 2026`, `₹ 12 , 500 . 00`,
  `1.234 , 56 €` and spaced-out digits after a currency marker
  (`₹ 1 2 5 0 0`) are joined. The comma in `January 15, 2026` is
  not mistaken for an amount group.
- **₹ misreads** — `₨`, `Rs` read as `R5.` (`R5. 12,500`), `रु.`/`रू`,
  `रुपये`, `రూపాయలు` and spelled-out `rupees` all anchor an INR
  amount.

The same cleanup is available to uploads as
`rag.uploads.clean_ocr_text`, applied in
`SessionStore.add_document(..., kind="ocr")` only — pasted or
file-extracted text is indexed verbatim, never rewritten.

## Dataset

`training/eval/ocr_benchmark.jsonl` — 48 author-labelled sample
documents, 12 per language (`te`, `hi`, `de`, `en`). The original 16
are clean invoice/receipt/agreement/letter documents; the other 32
are labelled noisy-OCR variants (8 per language, `doc_type` names
the noise): O/0 and l/1 confusions, broken spacing, ₹ misreads,
two-digit years (including the 1900s pivot), lakh/crore/thousand
amounts, English word amounts, and Bengali, Tamil, Kannada,
Malayalam, Gujarati, Punjabi and Odia digit documents (Telugu and
Devanagari digits are in the original set). Reference text scores
100% per language, and a test additionally requires each document
to extract *exactly* its labelled date and amount — no extras
hallucinated from invoice numbers or noise.

Honest scope: this is a small, author-labelled regression harness.
A perfect score on the reference text proves the extractor and labels
agree — it is **not** a claim about OCR quality on arbitrary scans.
Grow the set with real (consented, redacted) documents per language
before drawing quality conclusions.

## Run it

```bash
# Extractor/label sanity check on the reference text
python -m rag.ocr_benchmark

# Score a real OCR engine: JSONL rows {"id": ..., "ocr_text": ...}
python -m rag.ocr_benchmark --predictions ocr_output.jsonl \
    --out report.json --markdown report.md

# Regression gate against a saved baseline report
python -m rag.ocr_benchmark --predictions ocr_output.jsonl \
    --baseline training/eval/ocr_baseline.json \
    --fail-on-regression   # exit 1 if any language dropped
```

`--tolerance 0.05` allows a per-language metric to drop by up to
5 points before it counts as a regression. A language missing from
the current report is always a regression.

Baseline for the shipped dataset:
`training/eval/ocr_baseline.json` / `ocr_baseline.md`
(reference-text mode, all languages 100% — regenerate after changing
the dataset or extractor, and review the diff like a golden file).
Note: the baseline still carries the old 16-document counts; its
per-language metrics are all 100%, so the regression gate above
still passes against the 48-document set, but regenerate it to
refresh the counts.

## Adding documents

One JSON object per line: `id` (unique, `<lang>-<type>-<nn>`),
`language`, `doc_type`, `text`, `fields`. Keep at least the same
count per language so accuracies stay comparable, and include the
formats that language's documents actually use (native digits/month
names for Telugu/Hindi, decimal comma for German) plus the OCR
noise its scans actually produce (confusions, broken spacing,
currency misreads). Never train on this set — it is held out for
evaluation, like `training/eval/multilingual_eval.jsonl`.
