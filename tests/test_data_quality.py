"""Data-quality guards for the shipped corpus, datasets and eval set.

These tests keep the expanded WiseNtry-1B training data honest and
usable: no empty or duplicated documents, QA answers grounded in
their hinted source, a valid labelled eval set, and a model
artefact whose counts match the data it was trained on.
"""

import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from rag.ingest import ingest_many, load_many
from rag.text import normalize, tokenize

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
DATASETS = ROOT / "data" / "datasets"
EVAL = ROOT / "data" / "eval" / "questions.json"
MODEL = ROOT / "data" / "model" / "knov-1b.json"


def _qa_rows():
    rows = []
    for path in sorted(DATASETS.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append((path.name, json.loads(line)))
    return rows


class CorpusQualityTests(unittest.TestCase):
    def test_corpus_documents_nonempty_with_headings(self):
        files = sorted(CORPUS.glob("*.md"))
        self.assertGreaterEqual(len(files), 20)
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertGreater(len(text), 1200, path.name)
            self.assertIn("\n## ", text, path.name)

    def test_no_duplicate_substantive_chunks(self):
        chunks = ingest_many([(CORPUS, "corpus"), (DATASETS, "dataset")])
        self.assertGreaterEqual(len(chunks), 600)
        texts = [normalize(c.text) for c in chunks if len(c.text) >= 100]
        duplicates = [t for t, n in Counter(texts).items() if n > 1]
        self.assertEqual(duplicates, [])

    def test_sources_and_records_grew(self):
        chunks = ingest_many([(CORPUS, "corpus"), (DATASETS, "dataset")])
        self.assertGreaterEqual(len({c.source for c in chunks}), 30)


class DatasetQualityTests(unittest.TestCase):
    def test_qa_rows_valid_unique_and_labelled(self):
        rows = _qa_rows()
        self.assertGreaterEqual(len(rows), 220)
        questions = [normalize(r["question"]) for _, r in rows]
        self.assertEqual(len(questions), len(set(questions)))
        for name, row in rows:
            self.assertTrue(row["question"].strip(), name)
            self.assertTrue(row["answer"].strip(), name)
            self.assertIn("synthetic", row.get("_note", ""), name)

    def test_qa_source_hints_exist_and_answers_grounded(self):
        documents = load_many([(CORPUS, "corpus"), (DATASETS, "dataset")])
        by_source = {}
        for doc in documents:
            by_source[doc.source] = by_source.get(doc.source, "") + " " + doc.text
        grounded = 0
        hinted = 0
        for _name, row in _qa_rows():
            hint = row.get("source_hint")
            if not hint:
                continue
            hinted += 1
            self.assertIn(hint, by_source)
            answer_terms = set(tokenize(row["answer"]))
            source_terms = set(tokenize(by_source[hint]))
            overlap = len(answer_terms & source_terms) / max(len(answer_terms), 1)
            if overlap >= 0.30:
                grounded += 1
        # Most authored answers quote/paraphrase their hinted source;
        # a minority (e.g. interview advice) add guidance beyond it.
        self.assertGreaterEqual(grounded / hinted, 0.88)

    def test_german_vocab_no_duplicate_terms(self):
        terms = []
        for name in ("german_work_vocab.csv", "german_vocab_2.csv"):
            with open(DATASETS / name, encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    term = normalize(row["german"])
                    for article in ("der ", "die ", "das "):
                        if term.startswith(article):
                            term = term[len(article):]
                    terms.append(term)
                    self.assertTrue(row["english"].strip())
                    self.assertTrue(row["example_sentence"].strip())
        self.assertGreaterEqual(len(terms), 110)
        self.assertEqual(len(terms), len(set(terms)))

    def test_new_dataset_files_present_with_counts(self):
        expected = {
            "world_qa_2.jsonl": 60,
            "data_science_qa.jsonl": 40,
            "interview_qa.jsonl": 30,
            "math_qa.jsonl": 30,
        }
        for name, count in expected.items():
            lines = [
                line for line in (DATASETS / name)
                .read_text(encoding="utf-8").splitlines() if line.strip()
            ]
            self.assertEqual(len(lines), count, name)


class EvalAndModelQualityTests(unittest.TestCase):
    def test_eval_set_valid_and_balanced(self):
        payload = json.loads(EVAL.read_text(encoding="utf-8"))
        questions = payload["questions"]
        self.assertGreaterEqual(len(questions), 80)
        texts = [normalize(q["question"]) for q in questions]
        self.assertEqual(len(texts), len(set(texts)))
        sources = {p.name for p in CORPUS.glob("*.md")}
        sources |= {p.name for p in DATASETS.iterdir() if p.is_file()}
        answerable = [q for q in questions if q.get("expected_source")]
        out_of_corpus = [q for q in questions if not q.get("expected_source")]
        self.assertGreaterEqual(len(out_of_corpus), 10)
        for question in answerable:
            self.assertIn(question["expected_source"], sources)
        for question in questions:
            self.assertIn(question["language"], ("en", "de"))

    def test_model_artefact_matches_shipped_data(self):
        artefact = json.loads(MODEL.read_text(encoding="utf-8"))
        chunks = ingest_many([(CORPUS, "corpus"), (DATASETS, "dataset")])
        counts = artefact["training_counts"]
        self.assertEqual(counts["chunks"], len(chunks))
        self.assertEqual(counts["sources"], len({c.source for c in chunks}))
        self.assertGreaterEqual(counts["qa_pairs"], 250)
        self.assertTrue(0.05 < artefact["abstention_threshold"] < 0.8)
        self.assertIn("not a neural", artefact["kind"])


if __name__ == "__main__":
    unittest.main()
