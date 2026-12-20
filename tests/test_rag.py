"""Unit tests for ingestion, retrieval, answering and evaluation."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rag.answer import answer_question, confidence_score, format_citations, Citation
from rag.evaluate import EvalReport, EvalRow, load_questions, run_evaluation
from rag.ingest import Document, chunk_document, ingest, ingest_many, load_documents, split_sentences
from rag.retrieval import BM25, HybridRetriever, Tfidf, reciprocal_rank_fusion
from rag.text import expand_query, normalize, tokenize

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"


def make_retriever() -> HybridRetriever:
    return HybridRetriever(ingest(CORPUS))


class TestText(unittest.TestCase):
    def test_umlaut_normalisation(self):
        self.assertEqual(normalize("Krankenversicherung für Ärzte"), "krankenversicherung fuer aerzte")
        self.assertEqual(normalize("Straße"), "strasse")

    def test_tokenize_removes_stopwords(self):
        tokens = tokenize("How many hours can a Werkstudent work?")
        self.assertIn("werkstudent", tokens)
        self.assertIn("hours", tokens)
        self.assertNotIn("how", tokens)

    def test_tokenize_keeps_domain_and_parts(self):
        tokens = tokenize("Visit roledost.app today")
        self.assertIn("roledost.app", tokens)
        self.assertIn("roledost", tokens)

    def test_synonym_expansion_german_to_english(self):
        expanded = expand_query("Gehalt und Bewerbung")
        self.assertIn("salary", expanded)
        self.assertIn("application", expanded)

    def test_synonym_expansion_english_to_german(self):
        expanded = expand_query("health insurance and registration")
        self.assertIn("krankenversicherung", expanded)
        self.assertIn("anmeldung", expanded)

    def test_synonym_expansion_multiword(self):
        expanded = expand_query("working student hours")
        self.assertIn("werkstudent", expanded)


class TestIngest(unittest.TestCase):
    def test_load_documents(self):
        documents = load_documents(CORPUS)
        self.assertGreaterEqual(len(documents), 6)
        sources = {d.source for d in documents}
        self.assertIn("werkstudent-basics.md", sources)
        self.assertIn("world-geography.md", sources)

    def test_chunking_keeps_heading_metadata(self):
        chunks = ingest(CORPUS)
        self.assertTrue(all(c.source and c.heading and c.text for c in chunks))
        self.assertTrue(any("Anmeldung" in c.heading for c in chunks))

    def test_chunk_ids_are_stable_and_unique(self):
        first = [c.chunk_id for c in ingest(CORPUS)]
        second = [c.chunk_id for c in ingest(CORPUS)]
        self.assertEqual(first, second)
        self.assertEqual(len(first), len(set(first)))

    def test_sentence_chunking_with_overlap(self):
        body = " ".join(f"Sentence number {i} about Berlin students." for i in range(30))
        document = Document(source="x.md", title="X", text=f"# X\n\n## Topic\n\n{body}")
        chunks = chunk_document(document, max_chars=200, overlap_sentences=1)
        self.assertGreater(len(chunks), 1)
        # Overlap: last sentence of chunk 1 reappears at start of chunk 2.
        last = split_sentences(chunks[0].text)[-1]
        self.assertIn(last, chunks[1].text)

    def test_sentence_split_keeps_domains_and_frameworks(self):
        sentences = split_sentences(
            "IQ Earners uses Next.js and lives at iqearners.online. It was built solo."
        )
        self.assertEqual(len(sentences), 2)
        self.assertIn("Next.js", sentences[0])
        self.assertIn("iqearners.online", sentences[0])

    def test_json_document_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "note.json").write_text(
                json.dumps({"title": "Note", "text": "Berlin Werkstudent note."}),
                encoding="utf-8",
            )
            documents = load_documents(tmp)
            self.assertEqual(documents[0].title, "Note")
            self.assertIn("Werkstudent", documents[0].text)


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = ingest(CORPUS)
        cls.retriever = HybridRetriever(cls.chunks)

    def test_bm25_ranks_relevant_chunk_first(self):
        ranking = BM25(self.chunks).rank(tokenize("Anmeldung Bürgeramt registration"))
        self.assertTrue(ranking)
        self.assertEqual(self.chunks[ranking[0][0]].source, "berlin-admin.md")

    def test_tfidf_cosine_scores_bounded(self):
        ranking = Tfidf(self.chunks).rank(tokenize("Python SQL Power BI"))
        for _index, score in ranking:
            self.assertGreater(score, 0)
            self.assertLessEqual(score, 1.0001)

    def test_rrf_fusion_rewards_agreement(self):
        fused = reciprocal_rank_fusion([[(1, 9.0), (2, 8.0)], [(2, 0.9), (3, 0.8)]])
        # Doc 2 appears in both lists, so it must outscore doc 1 and doc 3.
        self.assertGreater(fused[2], fused[1])
        self.assertGreater(fused[2], fused[3])

    def test_hybrid_search_german_query_finds_english_doc(self):
        results = self.retriever.search("Wie viele Stunden pro Woche Werkstudent?", top_k=3)
        self.assertEqual(results[0].chunk.source, "werkstudent-basics.md")

    def test_heading_boost_prefers_heading_match(self):
        results = self.retriever.search("health insurance Krankenversicherung", top_k=3)
        self.assertIn("health insurance", results[0].chunk.heading.lower())

    def test_search_returns_scores_and_matched_terms(self):
        results = self.retriever.search("Anmeldung Bürgeramt address registration Berlin", top_k=3)
        self.assertEqual(results[0].chunk.source, "berlin-admin.md")
        self.assertGreater(results[0].bm25_score, 0)
        self.assertIn("anmeldung", results[0].matched_terms)


class TestAnswering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = make_retriever()

    def test_answer_has_citations(self):
        answer = answer_question(
            self.retriever,
            "How many hours per week can a Werkstudent work during the semester?",
            use_llm=False,
        )
        self.assertFalse(answer.abstained)
        self.assertIn("[1]", answer.text)
        self.assertIn("Sources:", answer.text)
        self.assertIn("20 hours", answer.text)
        self.assertTrue(answer.citations)

    def test_abstains_out_of_corpus(self):
        answer = answer_question(
            self.retriever,
            "What are tomorrow's winning lottery numbers?",
            use_llm=False,
        )
        self.assertTrue(answer.abstained)
        self.assertIn("don't have reliable evidence", answer.text)

    def test_confidence_higher_for_in_corpus(self):
        good = self.retriever.search("Werkstudent hours per week semester")
        bad = self.retriever.search("capital France Eiffel Tower")
        self.assertGreater(
            confidence_score("Werkstudent hours per week semester", good),
            confidence_score("sourdough bread baking oven recipe", bad),
        )

    def test_citation_formatting(self):
        text = format_citations([Citation(1, "a.md", "Topic", "abc"), Citation(2, "b.md", "", "def")])
        self.assertIn("[1] a.md — Topic", text)
        self.assertIn("[2] b.md", text)

    def test_no_llm_key_means_extractive(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            answer = answer_question(
                self.retriever, "How many hours can a Werkstudent work?", use_llm=True
            )
        self.assertEqual(answer.mode, "extractive")
        self.assertFalse(answer.abstained)


class TestEvaluation(unittest.TestCase):
    def test_eval_metrics_math(self):
        rows = [
            EvalRow("q1", "en", "a.md", ["a.md"], 1, False, 0.9),
            EvalRow("q2", "en", "b.md", ["c.md", "b.md"], 2, False, 0.8),
            EvalRow("q3", "en", "d.md", ["c.md"], None, False, 0.5),
            EvalRow("q4", "en", None, [], None, True, 0.0),
        ]
        report = EvalReport(rows=rows)
        self.assertAlmostEqual(report.recall_at(1), 1 / 3)
        self.assertAlmostEqual(report.recall_at(3), 2 / 3)
        self.assertAlmostEqual(report.mrr, (1 + 0.5 + 0) / 3)
        self.assertEqual(report.abstention_accuracy, 1.0)

    def test_real_eval_set_is_strong(self):
        questions = load_questions(ROOT / "data" / "eval" / "questions.json")
        self.assertGreaterEqual(len(questions), 28)
        # Shipped default indexes corpus + datasets together.
        retriever = HybridRetriever(ingest_many([
            (CORPUS, "corpus"), (ROOT / "data" / "datasets", "dataset"),
        ]))
        report = run_evaluation(retriever, questions)
        self.assertGreaterEqual(report.recall_at(3), 0.9)
        self.assertEqual(report.abstention_accuracy, 1.0)
        self.assertEqual(report.false_abstentions, 0)


if __name__ == "__main__":
    unittest.main()
