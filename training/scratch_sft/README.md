# WiseNtry AI — Scratch SFT Dataset (v0.5.0)

A from-scratch SFT corpus for **WiseNtry-1B**, built locally with a
deterministic generator (seed 42). Growth: 5,685-row seed → 21,108
train (v0.2) → 31,188 (v0.3, natural multi-turn) → 53,820 (v0.4) →
**102,932 train rows** (v0.5) with **11,428 held-out** rows.

## Honest provenance

- Every row is `source: "templated_authored_seed"`: authored templates
  with programmatically varied names, cities, numbers, documents and
  languages, with computed correct answers (totals, GST, EMI, SIP,
  factorials, percentages, probabilities, code outputs, BMI, physics).
- **No teacher model generated these rows.** No user data, no scraped
  text, no third-party dataset text is included. Reddit data, if ever
  ingested via `training/reddit_ingest/`, stays quarantined under its
  own source label and is **not** part of this dataset.
- Templated data teaches format, script/language behaviour, extraction,
  correction and follow-up patterns well, but it is narrower than
  natural human/teacher data. Scale-up path below keeps provenance
  labels separate per source.

## Contents

| File | Rows | Purpose |
|---|---:|---|
| `training/data/knov_scratch/train.jsonl` | 102,932 | SFT training |
| `training/data/knov_scratch/eval_heldout.jsonl` | 11,428 | Held-out eval — never train on this |
| `training/data/knov_scratch/manifest.json` | — | Counts per category/language, seed, SHA-256 |

Categories (train, 23): natural conversation (multi-turn) 49,680 ·
documents 10,400 · Indian languages 6,579 · career/jobs 3,888 ·
world languages 3,744 · coding 3,417 · government services 2,996 ·
creative writing 2,895 · finance/money 2,531 · study help 2,268 ·
research/sources 1,383 · correction/abstention 1,328 · reasoning
1,311 · geography 1,309 · science 1,300 · conversation 1,296 ·
detailed answers 1,269 · technology basics 1,210 · tools/agents
1,037 · health/wellness 955 · data analytics 783 · maths practice
748 · safety/privacy 605.

Languages (34): Hindi, Telugu, Tamil, Bengali, Marathi, Kannada,
Malayalam, Gujarati, Punjabi, Odia, Assamese, Urdu, Sanskrit, Nepali,
Sinhala, Maithili, Kashmiri, Sindhi, Konkani, Dogri, German, English,
Arabic, French, Spanish, Russian, Italian, Portuguese, Dutch,
Japanese, Korean, Thai, Vietnamese, Indonesian — replies in the
user's language/script, including native-script greetings,
translations, context drills and native multi-turn dialogues
(Hindi/Telugu/Tamil/Bengali/Marathi/Kannada/Malayalam/German).

New in v0.5 (`training/scratch_sft/expansion_v05.py`): 30,000 more
natural multi-turn conversations (25 new scenario families: college
admission, hostel life, part-time jobs in Germany, laptop buying,
learning plans, YouTube/freelancing, renovation, vehicle service,
pets, elder care, scholarships, research papers, data portfolios,
German bureaucracy, festival cooking, monsoon safety, local
marketing, wellbeing, society disputes + native-script shopping
dialogues), deeper documents (receipts with GST, salary slips,
utility bills, marksheets, tickets, rent receipts, bank statements),
coding (gcd/lcm, primes, Fibonacci, debugging, SQL joins, JS, regex,
git), maths practice, science, geography (state/country capitals,
map scale, time zones), technology basics, and 8 more world
languages.

New in v0.4 (`training/scratch_sft/expansion_v04.py`): 14,000 natural
conversations (18 families), finance/money, data analytics, health/
wellness, creative writing, government services, world languages,
Konkani + Dogri.

New in v0.3: natural multi-turn conversations
(`training/scratch_sft/natural_convos.py`, 21 scenario families) —
3–4 exchanges each with follow-ups, in-conversation corrections and
memory, clarification-then-answer, casual and code-mixed
Hinglish/Tenglish, native-script language-learning dialogues, and
Indian daily contexts.

Each expansion batch was split separately (every 10th row per
category to held-out), so **all earlier train/held-out membership is
frozen unchanged** — verified by first-prompt set comparison — with
zero shared first prompts or full conversations between splits.

Each row is chat JSONL: `messages` (system, then alternating
user/assistant ending with assistant; single-turn rows have one
exchange, natural-conversation rows have 3–4) + `category`,
`language`, `source`, `tags`. System prompt names WiseNtry AI.

## Pipeline

```bash
python3 training/scratch_sft/make_wisentry_scratch_sft.py      # regenerate (seed 42)
python3 training/scratch_sft/validate_wisentry_scratch_sft.py  # schema/dedupe/leak checks
```

Validator enforces: ≥100,000 train / ≥10,000 held-out rows, ≥40,000
multi-turn train / ≥4,000 multi-turn held-out rows, all 23 categories
in both splits (≥100 train rows each), ≥32 languages, alternating
user/assistant roles ending with assistant, natural-conversation rows
genuinely multi-turn, non-empty content, WiseNtry system prompt, honest
source label, and **zero first-prompt or full-conversation overlap**
between train and held-out (no eval leakage).

## How to train WiseNtry-1B on this

1. Regenerate + validate (above).
2. QLoRA SFT the WiseNtry-1B base on `train.jsonl` only (chat template
   matching the base model), 2–3 epochs, packing off for short rows.
   At ~103k rows this is a multi-hour Kaggle T4 run — checkpoint and
   resume rather than one fragile session.
3. Evaluate on `eval_heldout.jsonl` only: per-category and
   per-language exact/field checks (invoice/receipt totals, code
   outputs, script correctness), plus manual reading of samples.
4. Publish weights + dataset card stating the templated-seed
   provenance.

## Scale-up beyond 100k (next steps, in order)

1. Add reviewed teacher-generated rows as a **separate** source label
   (e.g. `teacher_distilled_reviewed`) — never relabel them as
   authored. Naturalness is the main gap templated data cannot fill.
2. Add human-reviewed Indian-language rows, especially Telugu/Hindi/
   German field extraction, matching the per-language OCR benchmark.
3. Reddit/community data only via the official API pipeline in
   `training/reddit_ingest/`, quarantined, licence-confirmed and
   human-reviewed under its own source label.
4. Keep the frozen held-out set; grow it, never train on it.
5. Dedupe by prompt, filter by length/quality, and re-run the
   validator before every training run.

## v0.6.0 detailed-answer expansion (2026-12-23)

`training/scratch_sft/detailed_v06.py` adds 40,000 detailed train +
4,444 held-out rows (150–350-word structured answers; math/reasoning/
finance always numbered formula → substitution → calculation → check
→ final answer, including simple arithmetic) and writes the combined
142,932 train / 15,872 held-out corpus to
`training/data/knov_scratch_detailed/`. This v0.5 directory and its
files are preserved unchanged. New rows carry the honest source label
`templated_authored_detailed_seed`. See the v0.6 README in that
directory for counts, distributions and validation.
