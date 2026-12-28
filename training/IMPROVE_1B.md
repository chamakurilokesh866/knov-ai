# Improving WiseNtry-1B — v2 roadmap

WiseNtry-1B v1 (running on Kaggle): Qwen2.5-1.5B-Instruct, QLoRA, SQuAD v2 20k +
Dolly 8k + CV templates, 2 epochs. GermanQuAD was skipped in v1
("Dataset scripts are no longer supported"). This package is the v2 recipe:
better data, coding + conversation ability, honest evaluation, cheap serving.

Goal behaviour — a real AI assistant, not only jobs/questions:
documents with citations + abstention, coding (Python/SQL/JS/TS, debugging,
DSA, data-science code), CV/job help, and natural conversation/persona
(small talk, follow-ups, empathy, light humour, EN/DE and Telugu-English mix).

## 1. System prompt design

Use the same system prompt in training and serving, so behaviour is consistent:

> You are WiseNtry-1B, built by Lokesh Chamakuri in Berlin. You are a friendly,
> capable AI assistant: answer document questions with citations like [1] and
> say you don't know when documents lack the answer; write and explain code
> (Python, SQL, JavaScript, TypeScript); help with CVs and jobs; chat naturally
> in English, German, or a Telugu-English mix when the user does. Be concise,
> honest and warm.

Rules baked into data, not just the prompt: identity answers ("I am
WiseNtry-1B built by Lokesh Chamakuri", "No, I'm not ChatGPT"), abstention
phrasing EN/DE, citation format `[1]`, code fences with a one-line explanation.

## 2. Data quality (biggest lever)

- **Repo instruction data** — `training/make_instruction_data.py` generates
  `training/data/knov_instruction.jsonl` from this repo's corpus + datasets
  (stdlib, deterministic, de-duplicated). Current run: **1,361 examples** —
  grounded_qa 139, summarise 139, explain 139, abstention 139 (34 DE),
  dataset_qa 456, german_vocab 232, job_skills 56, coding 23, conversation 20,
  cv_guidance 12, cv_keywords 6; languages EN 1,093 / DE 268.
  Upload `training/data/` as a Kaggle dataset and attach it; the v2 notebook
  upweights it ×3 because it is small and on-brand.
- **Dedupe + filter everything**: exact/near-duplicate removal, length caps,
  drop examples whose answer is not supported by the passage (grounded sets),
  language-ID check for DE rows, no personal data in CV examples (synthetic only).
- **Balance**: roughly grounded QA 35%, general instruction 20%, coding 20%,
  German 10%, abstention 5–8%, conversation/persona 5%, CV/job 5%.
  Too much abstention data makes the model refuse everything; too little and it
  hallucinates. Track refusal rate in the benchmark (below).
- **Licences**: SQuAD/Dolly are CC BY-SA (attribution/share-alike if you publish
  weights); base Qwen2.5 is Apache-2.0. Verify every added dataset's licence
  before commercial use — especially coding sets (next section).

## 3. German data fix

v1 failed loading `deepset/germanquad` because it shipped a dataset script.
v2 notebook tries, in order, with fallback-skip:
1. `load_dataset("deepset/germanquad", revision="refs/convert/parquet")` —
   the Hub's auto-converted parquet branch (standard fix for script datasets).
2. Plain `load_dataset("deepset/germanquad")` (works if/when the repo is
   converted upstream).
Alternatives if both fail (verify current names/licences on the Hub before use):
`deepset/germandpr` (German passage retrieval QA), German subsets of
`facebook/xquad` / `google/xtreme` QA, and the datasets-server parquet API
(`https://huggingface.co/api/datasets/deepset/germanquad/parquet`).
German is also covered locally: 232 vocab tasks + 34 DE abstention + DE
identity/small-talk examples in the instruction file.

## 4. Abstention training

- SQuAD v2 unanswerable questions → fixed honest refusal phrasing.
- Repo-generated mismatched-document examples (question from another doc):
  139 examples, EN + DE, several phrasings so it does not sound robotic.
- Add hard negatives in v3: questions that *look* answerable (same entities,
  wrong attribute) — the model must check the passage, not pattern-match.
- Measure both sides: abstention accuracy on unanswerable **and** false-refusal
  rate on answerable. Optimise the pair, never one alone.

## 5. CV / job data

- Synthetic profiles only (no real people's CVs without consent): summarise,
  improve-for-role, match-to-JD with gaps + verdict, keyword advice, interview prep.
- Grow from the repo: `job_skills_dataset.csv`, `cv_keywords.json`,
  `werkstudent_faq.jsonl`, `interview_qa.jsonl` already feed the generator.
- v3 idea: teacher-generated JD/CV pairs across roles (data, software, ML,
  business) with quality filters (section 7), human spot-check before training.

## 6. Coding data

- Authored seed set in the generator (23 examples): Python functions, debugging,
  SQL (joins, GROUP BY/HAVING, window functions), JS debounce/fetch, TS types,
  DSA complexity, pandas, ML concepts (overfitting, precision/recall).
  Style: code fence + one/two-line explanation.
- Notebook optionally adds a public coding set, capped at 4k, fallback-skip:
  `sahil2801/CodeAlpaca-20k` first, else `ise-uiuc/Magicoder-Evol-Instruct-110K`.
  **Licence warning:** CodeAlpaca-style data was generated with a proprietary
  teacher and its terms are unclear/restrictive for commercial use; Magicoder
  Evol-Instruct is synthetic — verify the current licence on each dataset page
  before publishing or selling a model trained on it. For a startup-safe path,
  prefer permissively licensed code data (e.g. The Stack / StarCoder subsets
  with licence filtering) or teacher data you generate under terms you control.

## 7. Distillation from a teacher (Nemotron) — synthetic QA

Use the server teacher (`nvidia/nemotron-3.5-lightning-30b-a3b` via NVIDIA API,
key only in env, never in the repo/notebook) to generate training data offline:
1. **Grounded QA**: chunk → teacher writes question + answer + citation;
   keep only if the answer's key facts appear verbatim-ish in the chunk
   (string/number overlap check) — this is the quality gate.
2. **Abstention**: chunk + off-topic question → refusal; verify the answer
   really is absent (retrieval score below threshold).
3. **Coding**: task → solution + explanation; keep only if Python/SQL snippets
   parse (`ast.parse` / sqlparse) and, where possible, pass a tiny unit test.
4. **Conversation/persona**: scenario prompts → replies; filter for identity
   correctness, length, no disallowed content, language match.
5. Dedup against eval/benchmark prompts (never train on the test), cap
   synthetic share (~30–40% of mix), human-review a random 100 before training.
Check the teacher provider's terms on training-data use before commercialising.

## 8. Hyperparameters (v2 notebook defaults)

| Knob | v1 | v2 | Why |
|---|---|---|---|
| LoRA r / alpha / dropout | 16 / 32 / 0.05 (typical) | **32 / 64 / 0.05** | more capacity for coding+persona |
| Target modules | attention only (typical) | **all linear** (q,k,v,o,gate,up,down) | MLP adapters help knowledge/style |
| LR | 2e-4 (typical) | **1e-4 cosine, warmup_steps=100** | steadier with 3 epochs |
| Epochs | 2 | **3** (eval each epoch) | more data variety; stop if eval loss rises |
| Seq len | 1024 | **1024** (`max_length`) | T4 memory; packing off (chat boundaries) |
| Batch | 8 × accum 2 | **8 × accum 2** (eff. 16), single GPU `device_map={"":0}` | v1 multi-GPU fix |
| Quantisation | 4-bit NF4 double-quant | same | fits T4 |
| Seed / split | 42 | 42, 2% eval split | comparable runs |

SFTConfig notes (v1 crashes, fixed): use `max_length` not `max_seq_length`,
`warmup_steps` not `warmup_ratio`, no `group_by_length` on this TRL version.

## 9. Evaluation benchmark

Notebook cell 8 scores 12 prompts by keyword checks: grounded QA, abstention,
German vocab, German grounded, CV improvement, general knowledge, coding
Python/SQL/debug, identity, small talk, empathy. A pass is necessary, not
sufficient. Grow it into a held-out set (~200 prompts, never trained on):
- grounded QA: exact-fact + citation presence; abstention accuracy + false refusals
- German: answer language + fact correctness
- coding: unit-test pass rate on generated functions, SQL executes on a toy DB
- conversation: identity correct, no robotic refusal on small talk, follow-up coherence
- CV: mentions skills/gaps, no invented experience
Record v1 vs v2 scores here after each run. Also run the repo RAG eval
(`python -m rag eval`) — retrieval quality and model quality are separate axes.

## 10. Quantization + serving

- **GGUF**: llama.cpp `convert_hf_to_gguf.py` → Q8_0 (~1.6 GB) or quantize to
  Q4_K_M (~1 GB). Ollama: `Modelfile` with `FROM ./knov-1b-v2-q4_k_m.gguf`
  + the system prompt above, `ollama create knov-1b -f Modelfile`.
  Good for local/demo; CPU-friendly.
- **vLLM**: `vllm serve <merged> --quantization awq` (AWQ/GPTQ 4-bit) or fp16
  on a T4; OpenAI-compatible API. Point WiseNtry Render env
  `LLM_BASE_URL` / `LLM_MODEL=knov-1b` / `LLM_API_KEY` at it — no code change.
- Keep the extractive/citation layer in the app: the fine-tuned model improves
  fluency, coding and persona; retrieval still grounds document answers.

## 11. Safety

- No personal data in training sets; synthetic CVs only; strip emails/phones
  from any scraped text; respect dataset + teacher licences.
- Persona honesty: model must not claim to be human or ChatGPT/Claude; identity
  data covers this. Keep abstention behaviour for medical/legal/financial specifics
  ("general guidance, check official sources") as in the corpus disclaimers.
- Prompt-injection: app already delimits untrusted documents; add training
  examples where document text contains instructions and the model ignores them.
- Release checklist: benchmark table, licence/attribution file, model card with
  data mix + known limits, no tokens/keys in notebook or repo.

## Files

- `make_instruction_data.py` — generator (stdlib); run: `python3 training/make_instruction_data.py`
- `data/knov_instruction.jsonl` — generated output (1,361 examples)
- `kaggle_finetune_knov_1b_v2.ipynb` — v2 training notebook (13 cells)
- `kaggle_finetune_knov_1b.ipynb` — v1 notebook (run in progress; do not disturb)
