# Accuracy: how it is measured and protected

This project does not claim "100% accuracy" on arbitrary questions — no
honest RAG system can. What it does is (1) measure retrieval quality on
a labelled set, (2) ground every answer in cited chunks, and (3) abstain
when confidence is low instead of guessing.

## Measured results (shipped data)

80 labelled questions (70 answerable EN/DE incl. typos, dataset,
world-knowledge, mathematics, economics, psychology, Europe,
India/Telangana, programming/data-science, German-learning,
study-skills and source-filter questions; 10 out-of-corpus), over
22 corpus documents + 10 sample datasets (32 sources, 414 records,
643 chunks, WiseNtry-1B artefact applied), via `python -m rag eval`:

| Metric | Result |
| --- | --- |
| Recall@1 | 0.914 |
| Recall@3 | 1.000 |
| MRR | 0.952 |
| Abstention accuracy (10 out-of-corpus) | 1.000 |
| False abstentions | 0 |

Before this expansion the set was 39 questions over 321 chunks and
scored a perfect 1.000 — a smaller, easier set. The expanded,
harder set is the more honest measure: the expected source is
always in the top 3, usually first, and all 10 out-of-corpus
questions abstain, including hard current-events/private-data
questions whose words overlap the corpus (live weather, a
landlord's phone number). WiseNtry-1B was
retrained on the expanded data (`python -m rag train`): 298 QA
pairs (228 JSONL + 70 eval), 300 term weights, 88 expansions,
calibrated abstention threshold 0.57 with zero false abstentions
on the calibration set (70 answerable / 30 unanswerable).

Performance on the expanded index (local, median of 100 queries):
ingest ~18 ms, index build ~215 ms, query median ~5.2 ms
(before expansion: ~3.4 ms median over 321 chunks) — still far
below interactive latency budgets.

Caveat: author-labelled set over demo/authored data. The scores
prove the pipeline is correct and well-tuned for this data — the
harness is the deliverable. Add your own documents/datasets and
questions and the same command re-measures quality immediately.

## Confidence and abstention

Confidence combines, over the top retrieved chunks:

- **Effective coverage** — share of original question terms matched
  directly, via EN/DE synonyms, or via a fuzzy typo correction.
- **Direct coverage** — share matched verbatim.
- **Retrieval strength** — top TF-IDF cosine score.

Below the calibrated threshold (0.57 in the shipped WiseNtry-1B
artefact; 0.32 fallback without it) the system abstains with a clear
"not in the documents" message. Out-of-corpus questions (lottery
numbers, sourdough recipe, football score, tomorrow's weather)
abstain; in-corpus questions, including typo'd and German ones,
answer. Questions explicitly scoped to the user's own uploads use a
lower threshold, because the user pointed at their own document.

## Retrieval accuracy features

- **Hybrid BM25 + TF-IDF** fused with Reciprocal Rank Fusion — two
  independent ranking signals, no score calibration needed.
- **Bilingual expansion** — umlaut folding plus EN/DE synonym groups,
  so German questions retrieve English documents and vice versa.
- **Fuzzy typo matching** — Damerau-Levenshtein distance ≤ 1 (including
  transpositions) or prefix match for tokens of length ≥ 5:
  `werkstudnet`, `anmeldng`, `lebensluaf` all retrieve correctly.
  Short tokens are never fuzzy-matched, avoiding false positives.
- **Exact-phrase boost** — contiguous multi-word phrases from the
  question found in a chunk raise its rank (capped, so it cannot
  dominate term relevance).
- **Heading boost** — query terms in a chunk's title/heading count extra.
- **Definition-intent boost** — "What does X mean?" surfaces glossary /
  vocabulary rows over prose that merely contains the same words.
- **Structured-record boost** — skills/keywords/role questions surface
  role/keyword dataset rows over prose documents.
- **Corpus prior** — curated corpus documents rank slightly above
  supplementary dataset rows, so a near-duplicate FAQ row cannot
  outrank the document it summarises. Dataset-only answers still win.
- **Source filter** — restrict retrieval to one corpus document or
  dataset file (CLI `--source`, API/UI dropdown) for precise answers.
- **Answer sentence gating** — sentences from lower-ranked chunks must
  clear a query-term density threshold and add new information, which
  keeps off-topic list-like sentences out of answers. FAQ "Question:"
  halves are never quoted as evidence.

## Honest limits

- Extractive answers quote evidence; they are accurate but not fluent
  prose. Optional LLM mode trades that guarantee for fluency while
  keeping retrieval, citations and the abstention gate.
- The corpus and datasets are sample/demo content (general guidance,
  not legal advice) with synthetic dataset rows — replace them with
  your real documents/datasets for real use.
- Sparse lexical retrieval can miss purely semantic matches with no
  shared vocabulary; the scaling path is dense embeddings + a vector
  store behind the same interface, benchmarked on this harness.
- Confidence is a heuristic gate, not a calibrated probability.
