"""Tests for v1.1: fuzzy/phrase retrieval, datasets, web UI/API."""

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from rag.answer import answer_question
from rag.ingest import Document, chunk_document, ingest, ingest_many, load_documents
from rag.retrieval import HybridRetriever
from rag.text import edit_distance, fuzzy_corrections, is_fuzzy_match
from rag.web import RagWebApp, escape_html, make_handler

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
DATASETS = ROOT / "data" / "datasets"


def full_retriever() -> HybridRetriever:
    return HybridRetriever(
        ingest_many([(CORPUS, "corpus"), (DATASETS, "dataset")])
    )


class TestFuzzy(unittest.TestCase):
    def test_edit_distance_transposition_is_one(self):
        self.assertEqual(edit_distance("lebensluaf", "lebenslauf"), 1)
        self.assertEqual(edit_distance("werkstudnet", "werkstudent"), 1)
        self.assertEqual(edit_distance("anmeldng", "anmeldung"), 1)
        self.assertEqual(edit_distance("same", "same"), 0)

    def test_fuzzy_match_rules(self):
        self.assertTrue(is_fuzzy_match("anmeldng", "anmeldung"))
        self.assertTrue(is_fuzzy_match("anmeld", "anmeldung"))  # prefix
        self.assertFalse(is_fuzzy_match("tax", "text"))  # too short
        self.assertFalse(is_fuzzy_match("banana", "berlin"))

    def test_fuzzy_corrections_against_vocabulary(self):
        vocab = {"anmeldung", "bewerbung", "berlin"}
        self.assertEqual(fuzzy_corrections("anmeldng", vocab), ["anmeldung"])
        self.assertEqual(fuzzy_corrections("anmeldung", vocab), [])  # exact

    def test_typo_questions_retrieve_correctly(self):
        retriever = full_retriever()
        cases = [
            ("How many hours can a werkstudnet work per week?",
             "werkstudent-basics.md"),
            ("Wie mache ich die Anmeldng beim Buergeramt?", "berlin-admin.md"),
            ("What should my Lebensluaf include?", "applications-and-cv.md"),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                results = retriever.search(question, top_k=3)
                self.assertEqual(results[0].chunk.source, expected)

    def test_typo_answer_is_grounded_not_abstained(self):
        answer = answer_question(
            full_retriever(),
            "How many hours can a werkstudnet work per week?",
            use_llm=False,
        )
        self.assertFalse(answer.abstained)
        self.assertIn("20 hours", answer.text)


class TestPhraseAndSourceFilter(unittest.TestCase):
    def test_exact_phrase_boost(self):
        chunks = []
        for source, text in [
            ("a.md", "The semester ticket covers public transport in Berlin."),
            ("b.md", "A ticket for the semester can cover transport costs."),
        ]:
            chunks.extend(chunk_document(Document(
                source=source, title=source,
                text=f"# {source}\n\n## Topic\n\n{text}",
            )))
        results = HybridRetriever(chunks).search("semester ticket", top_k=2)
        self.assertEqual(results[0].chunk.source, "a.md")
        self.assertGreater(results[0].phrase_boost, 1.0)

    def test_source_filter_restricts_results(self):
        retriever = full_retriever()
        results = retriever.search(
            "What does Bewerbung mean?", top_k=5,
            source="german_work_vocab.csv",
        )
        self.assertTrue(results)
        self.assertTrue(
            all(r.chunk.source == "german_work_vocab.csv" for r in results)
        )

    def test_source_filter_unknown_source_returns_empty(self):
        self.assertEqual(
            full_retriever().search("Berlin", source="nope.csv"), []
        )

    def test_answer_with_source_filter_cites_dataset_row(self):
        answer = answer_question(
            full_retriever(), "What does Bewerbung mean in English?",
            use_llm=False, source="german_work_vocab.csv",
        )
        self.assertFalse(answer.abstained)
        # v8: backend dataset names/rows hidden from users;
        # internal citation object still carries them.
        self.assertNotIn("german_work_vocab.csv", answer.text)
        self.assertIn("Source checked", answer.text)
        self.assertEqual(answer.citations[0].dataset, "german_work_vocab")
        self.assertEqual(answer.citations[0].row_id, 1)


class TestDatasets(unittest.TestCase):
    def test_csv_ingestion_column_aware_with_row_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "vocab.csv").write_text(
                "german,english,category\nBewerbung,application,application\n"
                "Gehalt,salary,work\n",
                encoding="utf-8",
            )
            chunks = ingest(tmp, kind="dataset")
        self.assertEqual(len(chunks), 2)
        self.assertIn("term: Bewerbung", chunks[0].text)
        self.assertIn("english: application", chunks[0].text)
        self.assertEqual(chunks[0].metadata["dataset"], "vocab")
        self.assertEqual(chunks[0].metadata["row_id"], 1)
        self.assertIn("row 1", chunks[0].citation_label())

    def test_jsonl_question_answer_and_term_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "faq.jsonl").write_text(
                json.dumps({"question": "What is Anmeldung?",
                            "answer": "Address registration."}) + "\n"
                + json.dumps({"term": "Gehalt", "definition": "salary"}) + "\n",
                encoding="utf-8",
            )
            documents = load_documents(tmp, kind="dataset")
        self.assertEqual(len(documents), 2)
        self.assertIn("Answer: Address registration.", documents[0].text)
        self.assertIn("term: Gehalt", documents[1].text)
        self.assertEqual(documents[1].metadata["row_id"], 2)

    def test_json_array_and_mapping_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "rows.json").write_text(json.dumps([
                {"title": "One", "text": "First record."},
                {"term": "Vertrag", "english": "contract"},
            ]), encoding="utf-8")
            Path(tmp, "keywords.json").write_text(json.dumps({
                "_about": "sample",
                "data analyst": ["Python", "SQL"],
            }), encoding="utf-8")
            documents = load_documents(tmp, kind="dataset")
        self.assertEqual(len(documents), 3)
        mapping = [d for d in documents if d.source == "keywords.json"]
        self.assertIn("role: data analyst", mapping[0].text)
        self.assertIn("Python, SQL", mapping[0].text)

    def test_shipped_datasets_counts(self):
        documents = load_documents(DATASETS, kind="dataset")
        from collections import Counter
        counts = Counter(d.source for d in documents)
        self.assertGreaterEqual(counts["werkstudent_faq.jsonl"], 25)
        self.assertGreaterEqual(counts["german_work_vocab.csv"], 50)
        self.assertGreaterEqual(counts["job_skills_dataset.csv"], 40)
        self.assertGreaterEqual(counts["cv_keywords.json"], 4)
        self.assertTrue(
            all(d.metadata.get("dataset") for d in documents)
        )

    def test_dataset_question_answered_with_dataset_citation(self):
        answer = answer_question(
            full_retriever(),
            "Welche Skills braucht ein Working Student Data Analyst "
            "in einem Berliner Fintech?",
            use_llm=False,
        )
        self.assertFalse(answer.abstained)
        self.assertNotIn("job_skills_dataset.csv", answer.text)
        self.assertTrue(answer.citations)
        self.assertEqual(answer.citations[0].source,
                         "job_skills_dataset.csv")


class TestAnswerQuality(unittest.TestCase):
    def test_german_hours_answer_has_no_interviews_sentence(self):
        answer = answer_question(
            full_retriever(),
            "Wie viele Stunden pro Woche darf ein Werkstudent in der "
            "Vorlesungszeit arbeiten?",
            use_llm=False,
        )
        self.assertIn("20 hours", answer.text)
        self.assertNotIn("Ask about the team", answer.text)
        self.assertNotIn("interviews.md", answer.text)


class TestWebApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = RagWebApp(full_retriever())

    def test_health_and_sources(self):
        health = self.app.health()
        self.assertEqual(health["status"], "ok")
        self.assertGreater(health["chunks"], 100)
        # v8: /api/sources is the user Library only — backend
        # corpus/datasets are never listed. Health stays technical.
        payload = self.app.sources()
        self.assertEqual(payload["sources"], [])
        self.assertEqual(payload["library"], [])

    def test_ask_api_shape(self):
        status, body = self.app.ask(
            {"question": "What does Bewerbung mean in English?", "top_k": 3}
        )
        self.assertEqual(status, 200)
        for key in ("answer", "citations", "confidence", "abstained",
                    "mode", "chunks"):
            self.assertIn(key, body)
        self.assertEqual(body["citations"][0]["source"],
                         "Source checked")
        self.assertEqual(body["sources_used"], ["Sources checked"])
        self.assertNotIn("Sources:", body["answer"])

    def test_ask_api_validation_errors(self):
        for payload in (
            {}, {"question": ""}, {"question": 42},
            {"question": "Berlin?", "top_k": 0},
            {"question": "Berlin?", "top_k": "5"},
            {"question": "Berlin?", "source": "nope.csv"},
            "not-a-dict",
        ):
            with self.subTest(payload=payload):
                status, body = self.app.ask(payload)
                self.assertEqual(status, 400)
                self.assertIn("error", body)

    def test_escape_html(self):
        self.assertEqual(
            escape_html('<script>alert("x")</script>'),
            "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;",
        )

    def test_live_server_endpoints(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.app))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/", timeout=5) as response:
                page = response.read().decode("utf-8")
            self.assertIn("WiseNtry AI", page)
            with urllib.request.urlopen(base + "/api/health", timeout=5) as r:
                self.assertEqual(json.loads(r.read())["status"], "ok")
            request = urllib.request.Request(
                base + "/api/ask",
                data=json.dumps(
                    {"question": "Wie mache ich die Anmeldng beim Buergeramt in Berlin?"}
                ).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as r:
                body = json.loads(r.read())
            self.assertFalse(body["abstained"])
            self.assertTrue(body["citations"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
