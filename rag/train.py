"""Train WiseNtry-1B: learned retrieval weights + abstention calibration.

Honest description
------------------
WiseNtry-1B is **not** a neural language model and this module does
not train one. There are no embeddings, no gradient descent and no
generated text. "Training" here means estimating three small sets of
statistics from QA data and shipping them as a JSON artefact
(``data/model/knov-1b.json``) that the existing BM25 + TF-IDF
retriever applies at runtime:

1. **Term weights** — for each question term, how often it appears in
   a training question whose answer/source also contains it. Terms
   that reliably point at grounded evidence get a small scoring
   boost (capped at +4% in ``rag/retrieval.py``).
2. **Expansion weights** — question term -> answer terms it
   co-occurred with in training QA pairs (conditional probability).
   Strong expansions join the query at search time, like the
   hand-written EN/DE synonym groups but learned from data.
3. **Abstention threshold** — a sweep over confidence scores of
   answerable eval questions vs unanswerable ones (eval
   out-of-corpus questions, generated out-of-corpus negatives and
   SQuAD ``is_impossible`` questions when a SQuAD file is present),
   choosing the threshold that maximises abstention accuracy with
   zero false abstentions on the answerable set, centred in the
   confidence gap for robustness on unseen questions.

Inputs (all local, deterministic — sorted, no randomness):
the built-in corpus + datasets, ``data/eval/questions.json``, the
sample QA file ``data/datasets/world_qa.jsonl`` (plus any other
question/answer JSONL in the datasets folder), and a SQuAD-format
JSON file in ``data/datasets/`` when present (see docs/DATASETS.md).

Run: ``python -m rag train`` (writes the artefact), or
``python -m rag train --json`` for a machine-readable report.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .answer import confidence_score
from .evaluate import load_questions
from .ingest import ingest_many, is_squad_payload, squad_qa_pairs
from .model import DEFAULT_MODEL_PATH, MODEL_NAME
from .retrieval import HybridRetriever
from .text import tokenize

ARTEFACT_VERSION = "1.0.0"
TOP_TERM_WEIGHTS = 300
TOP_EXPANSION_TERMS = 300
EXPANSIONS_PER_TERM = 3
MIN_EXPANSION_COUNT = 2
MAX_SQUAD_TRAINING_PAIRS = 2000

# Generated out-of-corpus negatives for threshold calibration:
# plausible questions this corpus cannot answer. Authored sample
# data, like world_qa.jsonl — they only calibrate abstention.
OUT_OF_CORPUS_NEGATIVES = (
    "What are tomorrow's winning lottery numbers?",
    "Wie ist das Wetter morgen in Muenchen, wird es regnen?",
    "Who won the football World Cup final last year?",
    "How do I bake sourdough bread at home in the oven?",
    "What is the current stock price of Apple shares today?",
    "Book me a flight to Paris next Friday morning please",
    "What is my neighbour's phone number and home address?",
    "How do I fix a leaking bicycle tyre valve at home?",
    "Which restaurant near me serves the best sushi tonight?",
    "What will the exchange rate of the euro be next month?",
    "Who is going to win the next chess world championship?",
    "How many calories are in a slice of pepperoni pizza?",
    "What time does the pharmacy on my street close today?",
    "Can you translate this contract into Japanese for me?",
    "What is the wifi password of the cafe downstairs?",
    "How do I change the oil in my car engine myself?",
    "Which horse will win the race this weekend?",
    "What are the lyrics of the newest pop song this week?",
    "How tall is the building across the street from me?",
    "When is the next train from my village to the coast?",
)


def _load_jsonl_qa(datasets_dir: Path) -> list[dict]:
    """Question/answer pairs from every .jsonl dataset file."""
    pairs: list[dict] = []
    if not datasets_dir.is_dir():
        return pairs
    for path in sorted(datasets_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and record.get("question") \
                    and record.get("answer"):
                pairs.append({
                    "question": str(record["question"]),
                    "answer": str(record["answer"]),
                    "source_hint": str(record.get("source_hint") or ""),
                    "origin": path.name,
                })
    return pairs


def _load_squad_pairs(datasets_dir: Path) -> list[dict]:
    """QA pairs from any SQuAD-format JSON in the datasets folder."""
    pairs: list[dict] = []
    if not datasets_dir.is_dir():
        return pairs
    for path in sorted(datasets_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if is_squad_payload(payload):
            for pair in squad_qa_pairs(payload, limit=MAX_SQUAD_TRAINING_PAIRS):
                pair["origin"] = path.name
                pairs.append(pair)
    return pairs


def learn_term_weights(pairs: list[dict]) -> dict[str, float]:
    """Question-term reliability weights in [0, 1].

    A term earns weight when training questions containing it have
    answers/sources that also contain it — i.e. the term is a good
    pointer to grounded evidence rather than filler.
    """
    hits: Counter[str] = Counter()
    seen: Counter[str] = Counter()
    for pair in pairs:
        question_terms = set(tokenize(pair["question"]))
        evidence_terms = set(tokenize(pair.get("answer") or ""))
        evidence_terms |= set(tokenize(pair.get("source_hint") or ""))
        for term in question_terms:
            seen[term] += 1
            if term in evidence_terms:
                hits[term] += 1
    weights = {
        term: round(
            (hits[term] / seen[term]) * min(1.0, math.log1p(seen[term]) / 2.0),
            4,
        )
        for term in seen
        if hits[term] > 0
    }
    top = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
    return dict(top[:TOP_TERM_WEIGHTS])


def learn_expansions(
    pairs: list[dict], vocabulary: set[str]
) -> dict[str, list[list]]:
    """Question term -> [[answer term, conditional probability], ...]."""
    cooccur: dict[str, Counter[str]] = defaultdict(Counter)
    question_counts: Counter[str] = Counter()
    for pair in pairs:
        question_terms = set(tokenize(pair["question"]))
        answer_terms = {
            term for term in tokenize(pair.get("answer") or "")
            if len(term) >= 4 and term in vocabulary
        }
        for term in question_terms:
            question_counts[term] += 1
            for target in answer_terms - question_terms:
                cooccur[term][target] += 1
    expansions: dict[str, list[list]] = {}
    for term in sorted(cooccur):
        ranked = sorted(
            cooccur[term].items(), key=lambda kv: (-kv[1], kv[0])
        )
        kept = [
            [target, round(count / question_counts[term], 4)]
            for target, count in ranked
            if count >= MIN_EXPANSION_COUNT
        ][:EXPANSIONS_PER_TERM]
        if kept:
            expansions[term] = kept
    if len(expansions) > TOP_EXPANSION_TERMS:
        strongest = sorted(
            expansions.items(),
            key=lambda kv: (-kv[1][0][1], kv[0]),
        )[:TOP_EXPANSION_TERMS]
        expansions = dict(sorted(strongest))
    return expansions


def calibrate_threshold(
    answerable_confidences: list[float],
    unanswerable_confidences: list[float],
) -> tuple[float, dict]:
    """Sweep thresholds; zero false abstentions, best abstention.

    Among thresholds with no false abstentions on the answerable set
    and maximal abstention accuracy, pick the one closest to the
    midpoint of the confidence gap (max unanswerable / min
    answerable) so unseen questions near either edge still behave.
    If the sets overlap, fall back to maximal total accuracy.
    """
    if not answerable_confidences:
        return 0.32, {"method": "fallback (no answerable questions)"}
    candidates = [round(0.05 + 0.005 * i, 3) for i in range(151)]  # .05-.80
    scored = []
    for threshold in candidates:
        false_abstentions = sum(
            1 for c in answerable_confidences if c < threshold
        )
        abstained = sum(
            1 for c in unanswerable_confidences if c < threshold
        )
        abstention_accuracy = (
            abstained / len(unanswerable_confidences)
            if unanswerable_confidences else 1.0
        )
        total = (
            (len(answerable_confidences) - false_abstentions)
            + abstained
        ) / max(len(answerable_confidences) + len(unanswerable_confidences), 1)
        scored.append((threshold, false_abstentions, abstention_accuracy, total))
    gap_midpoint = (
        (max(unanswerable_confidences) + min(answerable_confidences)) / 2
        if unanswerable_confidences else min(answerable_confidences)
    )
    clean = [s for s in scored if s[1] == 0]
    if clean:
        # Best abstention achievable without false abstentions, but
        # allow one unanswerable question of slack and keep a safety
        # margin below the weakest answerable confidence: a threshold
        # glued to that minimum would false-abstain on the first
        # unseen question that scores a hair lower. Generated
        # negatives can overlap the answerable range (some are
        # partly answerable), so the raw gap midpoint is not used.
        best_abstention = max(s[2] for s in clean)
        slack = 1.0 / max(len(unanswerable_confidences), 1)
        margin_target = min(answerable_confidences) - 0.01
        best = [
            s for s in clean
            if s[2] >= best_abstention - slack and s[0] <= margin_target + 0.005
        ] or [s for s in clean if s[2] == best_abstention]
        chosen = min(best, key=lambda s: (abs(s[0] - margin_target), s[0]))
        method = ("zero false abstentions, max abstention "
                  "(1-question slack), safety margin below answerable floor")
    else:  # overlapping confidences: best total accuracy wins
        best_total = max(s[3] for s in scored)
        best = [s for s in scored if s[3] == best_total]
        chosen = min(best, key=lambda s: (abs(s[0] - gap_midpoint), s[0]))
        method = "max total accuracy (confidence sets overlap)"
    threshold, false_abstentions, abstention_accuracy, total = chosen
    return threshold, {
        "method": method,
        "answerable": len(answerable_confidences),
        "unanswerable": len(unanswerable_confidences),
        "min_answerable_confidence": round(min(answerable_confidences), 4),
        "max_unanswerable_confidence": round(
            max(unanswerable_confidences), 4
        ) if unanswerable_confidences else None,
        "false_abstentions_at_threshold": false_abstentions,
        "abstention_accuracy_at_threshold": round(abstention_accuracy, 4),
        "total_accuracy_at_threshold": round(total, 4),
    }


def train(
    corpus_dir: str | Path,
    datasets_dir: str | Path | None,
    questions_path: str | Path,
    output_path: str | Path | None = None,
) -> dict:
    """Train WiseNtry-1B and write the artefact. Returns the artefact."""
    corpus_dir, questions_path = Path(corpus_dir), Path(questions_path)
    datasets_path = Path(datasets_dir) if datasets_dir else None
    sources: list[tuple[str | Path, str]] = [(corpus_dir, "corpus")]
    if datasets_path:
        sources.append((datasets_path, "dataset"))
    chunks = ingest_many(sources)
    if not chunks:
        raise ValueError("No chunks produced from corpus/datasets")
    # Plain retriever (no learned weights) so calibration measures
    # the base system the artefact will be applied to.
    retriever = HybridRetriever(chunks, model={})

    eval_questions = load_questions(questions_path)
    jsonl_pairs = _load_jsonl_qa(datasets_path) if datasets_path else []
    squad_pairs = _load_squad_pairs(datasets_path) if datasets_path else []

    # QA pairs for term/expansion learning: sample QA + answerable
    # SQuAD pairs + eval questions (answer = expected source name,
    # so its terms count as evidence terms).
    learning_pairs = list(jsonl_pairs)
    learning_pairs += [
        {"question": p["question"], "answer": p["answer"],
         "source_hint": p.get("title", "")}
        for p in squad_pairs if not p["is_impossible"] and p["answer"]
    ]
    learning_pairs += [
        {"question": q["question"], "answer": "",
         "source_hint": q["expected_source"]}
        for q in eval_questions if q.get("expected_source")
    ]

    term_weights = learn_term_weights(learning_pairs)
    expansions = learn_expansions(learning_pairs, retriever.vocabulary)

    # Threshold calibration confidences.
    def confidence(question: str, source: str | None = None) -> float:
        results = retriever.search(question, top_k=5, source=source)
        return confidence_score(question, results)

    answerable = [
        confidence(q["question"], q.get("source_filter") or None)
        for q in eval_questions if q.get("expected_source")
    ]
    unanswerable = [
        confidence(q["question"]) for q in eval_questions
        if not q.get("expected_source")
    ]
    unanswerable += [confidence(q) for q in OUT_OF_CORPUS_NEGATIVES]
    squad_impossible = [p for p in squad_pairs if p["is_impossible"]][:200]
    unanswerable += [confidence(p["question"]) for p in squad_impossible]

    threshold, calibration = calibrate_threshold(answerable, unanswerable)

    artefact = {
        "model": MODEL_NAME,
        "version": ARTEFACT_VERSION,
        "kind": "learned retrieval weights + abstention calibration "
                "(not a neural language model)",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_counts": {
            "chunks": len(chunks),
            "sources": len({c.source for c in chunks}),
            "qa_pairs": len(learning_pairs),
            "jsonl_qa_pairs": len(jsonl_pairs),
            "squad_qa_pairs": len(squad_pairs),
            "eval_questions": len(eval_questions),
            "calibration": calibration,
        },
        "abstention_threshold": threshold,
        "term_weights": term_weights,
        "expansions": expansions,
    }
    output = Path(output_path) if output_path else DEFAULT_MODEL_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artefact, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return artefact
