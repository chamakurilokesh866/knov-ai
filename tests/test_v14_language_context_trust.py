"""v14: language/script/task, corrections, verification, honest trust."""
import os
import unittest
from unittest import mock

from rag.answer import answer_question
from rag.features import trust_panel, truth_score
from rag.ingest import Chunk
from rag.multilingual_eval import load_cases, run_eval
from rag.retrieval import HybridRetriever
from rag.router import classify
from rag.ui import INDEX_HTML
from rag.verify import analyze_language, detect_correction, verify_answer
from rag.web import RagWebApp

HISTORY = [
    {"role": "user", "content": "write Lokesh name in Telugu text"},
    {"role": "assistant", "content": "लोकेश"},
]


def retriever():
    return HybridRetriever([Chunk(
        "c1", "berlin.md", "Berlin", "Capital",
        "Berlin is the capital of Germany. Paris is the capital "
        "of France.", 0, {})])


class LanguageLayer(unittest.TestCase):
    def test_analysis_separates_concepts(self):
        a = analyze_language("write Lokesh name in Telugu text")
        self.assertEqual(
            (a.input_language, a.requested_language,
             a.requested_script, a.task, a.subject),
            ("en", "te", "Telugu", "transliteration", "Lokesh"))

    def test_router_knowledge_modes(self):
        self.assertEqual(classify(
            "write Lokesh name in Telugu text").knowledge_mode,
            "general")
        self.assertEqual(classify("hi").knowledge_mode, "general")
        self.assertEqual(classify(
            "in my document what is the deadline?"
        ).knowledge_mode, "document")
        self.assertEqual(classify(
            "What is the capital of France?").knowledge_mode,
            "hybrid")
        # Translation never forces retrieval.
        route = classify("translate hello to Hindi")
        self.assertEqual((route.intent, route.sources),
                         ("language", []))


class CorrectionContext(unittest.TestCase):
    def test_exact_lokesh_conversation(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in list(os.environ):
                if key.endswith("_API_KEY"):
                    os.environ.pop(key)
            first = answer_question(
                retriever(), "write Lokesh name in Telugu text",
                use_llm=False)
            self.assertEqual(first.text, "లోకేష్")
            second = answer_question(
                retriever(), "that is hindi", use_llm=False,
                history=HISTORY)
        self.assertEqual(
            second.text,
            "Oh sorry! I made a mistake — let me fix that. "
            "I used the wrong script. You're right — I used "
            "Hindi script instead of Telugu. The correct "
            "Telugu spelling is లోకేష్.")
        self.assertTrue(second.correction)
        self.assertTrue(second.verification["passed"])

    def test_correction_variants(self):
        for text in ("wrong answer", "you misunderstood",
                     "I asked something else", "that is Hindi"):
            self.assertIsNotNone(
                detect_correction(text, HISTORY), text)
        self.assertIsNone(detect_correction(
            "What is wrong with this Python code and how do I "
            "fix the error in my function please?", HISTORY))
        self.assertIsNone(detect_correction("that is hindi", []))

    def test_web_correction_and_trust(self):
        app = RagWebApp.from_directories("data/corpus",
                                         "data/datasets")
        status, body = app.ask({
            "question": "that is hindi", "history": HISTORY,
            "images": False})
        self.assertEqual(status, 200)
        self.assertIn("లోకేష్", body["answer"])
        self.assertTrue(body["correction"])
        self.assertIsNone(body["trust_panel"]["score"])
        self.assertNotIn("Truth", body["trust_panel"]["summary"])
        self.assertIn("metrics", body["trust_panel"])


class VerificationTrust(unittest.TestCase):
    def test_verify_wrong_script_fails(self):
        v = verify_answer(
            question="write Lokesh name in Telugu text",
            answer="लोकेश", language="te",
            analysis=analyze_language(
                "write Lokesh name in Telugu text"))
        self.assertFalse(v.passed)
        self.assertIn("script", v.failures)

    def test_no_fabricated_percentages(self):
        general = truth_score(
            mode="general-ai", confidence=1.0, citations=[],
            abstained=False, answer="Something.")
        self.assertIsNone(general["score"])
        self.assertIsNone(general["grounded_pct"])
        self.assertEqual(
            general["metrics"]["grounding"]["status"], "unknown")
        self.assertIn("does not mean",
                      general["metrics"]["grounding"]["detail"])
        panel = trust_panel(general, decision_confidence=0.92)
        self.assertIn("Routing confidence 92%", panel["summary"])
        self.assertIn("No documents used", panel["summary"])
        cited = truth_score(
            mode="extractive", confidence=0.9,
            citations=[{"source": "a.md"}], abstained=False,
            answer="Berlin is the capital.")
        self.assertEqual(cited["citation_count"], 1)
        self.assertEqual(
            cited["metrics"]["grounding"]["status"], "pass")

    def test_ui_honest_trust(self):
        self.assertIn("trust-metrics", INDEX_HTML)
        self.assertIn("How is this calculated?", INDEX_HTML)
        self.assertIn("Routing confidence", INDEX_HTML)
        self.assertNotIn("Truth Score", INDEX_HTML)

    def test_health_v14(self):
        app = RagWebApp.from_directories("data/corpus",
                                         "data/datasets")
        health = app.health()
        self.assertEqual(health["version"], "v15.19")
        self.assertTrue(
            health["features"]["correction_detection"])
        self.assertTrue(health["features"]["honest_trust_metrics"])


class MultilingualEval(unittest.TestCase):
    def test_eval_suite_passes(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 18)
        report = run_eval(retriever(), cases)
        self.assertEqual(report["passed"], report["total"],
                         report["results"])
        self.assertEqual(report["pass_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
