# WiseNtry-1B Indian Languages Training Plan

Goal: WiseNtry replies fluently in **Hindi, Telugu, Tamil,
Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi, Odia,
Assamese, Urdu and Sanskrit**, plus English and German — including
Roman transliteration chat style ("ela unnaru", "kaise ho",
"eppadi irukkinga"), which is how many Indian users actually type.

## What works today (v9, no training needed)

- Script-first detection for every language above
  (`rag/languages.py`), with keyword disambiguation for shared
  scripts (Devanagari: Hindi/Marathi/Sanskrit; Bengali-Assamese:
  Bengali/Assamese) and transliteration detection.
- Localised greeting / thanks / help / suggestion templates in
  every language, reply-language picker (Settings + composer),
  Telugu-first mode, voice input + TTS locale per language.
- Fluent free-form answers in these languages come from the
  configured server AI engine instructed to reply in the user's
  language. Offline extractive answers stay in the document's
  language. The fine-tune below makes this capability *ours*.

## Datasets (check licence per dataset before use)

| Dataset | What | Languages | Licence notes |
|---|---|---|---|
| AI4Bharat **Sangraha** | Large verified/synthetic/unverified Indic corpora | 22 Indic | CC-BY-4.0 (verify subset) |
| AI4Bharat **IndicCorp v2** | Monolingual corpora | 11 Indic | CC-BY-4.0 |
| AI4Bharat **IndicTrans2 / BPCC** | Parallel corpora EN↔Indic | 22 Indic | CC-BY-4.0 / mixed — check |
| AI4Bharat **IndicAlign / IndicInstruct** | Instruction data | Indic | Check per-source licence |
| **FLORES-200** (Meta) | Evaluation sentences | 200 incl. all above | CC-BY-SA-4.0 — eval only, never train |
| **Samanantar** (AI4Bharat) | Parallel corpora | 11 Indic | CC-BY-4.0 |
| **WikiMatrix / CCAligned** | Mined parallel text | many | CC-BY-SA / research — caution |
| **OSCAR / mC4** | Web corpora | many | CC0-ish / ODC-BY — quality varies |
| Our own instruction set | `training/data/knov_instruction.jsonl` | EN/DE + generated Indic | Ours |

Rules: prefer CC-BY/CC0, record dataset + licence + version in a
manifest, never train on FLORES (evaluation contamination), strip
PII, dedupe, and keep a held-out native-speaker-reviewed set.

## Kaggle fine-tune v3 data mix (QLoRA, after v2)

Base: the WiseNtry-1B v2 checkpoint (Qwen2.5-1.5B LoRA lineage —
Qwen tokenisation already handles Indic scripts reasonably).
Continue LoRA (r32, alpha 64, lr 7e-5 cosine, 2 epochs, seq 1024)
on a balanced mix (~60k examples, Kaggle T4 feasible):

- 35% Indic instruction/chat (IndicInstruct-style + our templates
  expanded per language: greeting, help, CV, Berlin/Germany life,
  Werkstudent, documents) — roughly equal per language, Telugu
  and Hindi slightly upweighted (user base).
- 20% translation pairs EN↔Indic and DE↔Indic (BPCC/Samanantar
  subsets) — teaches cross-lingual grounding.
- 15% transliteration chat (Roman script Indic → reply in same
  style or native script per user preference).
- 15% grounded QA with citations + abstention examples in Indic
  languages (our differentiator: say "I don't know" in every
  language, correctly).
- 10% coding/conversation retention (avoid catastrophic
  forgetting of CodeMind behaviour).
- 5% Sanskrit + Urdu literary/formal register (smaller corpora,
  quality over quantity).

Per-language minimums before claiming support: 2k instruction
examples + 200 held-out eval prompts with native review. Languages
below that bar stay "beta" in the UI copy.

## Evaluation

- FLORES-200 devtest chrF/BLEU per language (eval only).
- IndicXTREME / IndicGLUE subsets where licences allow.
- Our own 50-prompt chat set per language: greeting, CV help,
  Berlin admin, coding, abstention, transliteration; scored by
  native speakers (fluency, correctness, script correctness).
- Regression: English/German eval set must not drop >2 points.

## Serving

Same path as WiseNtry-1B v1/v2: merge LoRA → GGUF Q4/Q8 for
Ollama or AWQ for vLLM → OpenAI-compatible endpoint →
`LLM_BASE_URL` / `LLM_MODEL=knov-1b` in Render. No UI change:
the language picker already sends `reply_language`, and detection
already routes native-script and transliterated input.

## Honest limits

- A 1.5B-class model will not match frontier models in low-resource
  languages (Odia, Assamese, Sanskrit especially). Label beta,
  keep the server-AI fallback, and keep abstention honest.
- Script correctness (conjuncts, nukta, chillu) needs native
  review; automated metrics miss it.
- Dataset licences change; re-verify at download time and keep
  the manifest with the checkpoint.
