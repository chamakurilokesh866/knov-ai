"""v14.1: natural, localised self-correction apologies."""
import unittest
from unittest import mock

import rag.answer as answer_module
from rag.answer import Answer, answer_question
from rag.ingest import Chunk
from rag.languages import (LANGUAGE_CODES, apology_text,
                           has_apology)
from rag.retrieval import HybridRetriever
from rag.verify import Correction, regen_instruction, verify_answer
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


class ApologyTemplates(unittest.TestCase):
    def test_all_languages_localised(self):
        self.assertEqual(len(LANGUAGE_CODES), 24)
        for code in LANGUAGE_CODES:
            for reason in (None, "script", "source"):
                text = apology_text(code, reason)
                self.assertTrue(text.strip(), (code, reason))
                self.assertTrue(has_apology(text), (code, text))
        # Script/source variants name what went wrong.
        self.assertIn("wrong script", apology_text("en", "script"))
        self.assertIn("wrong source", apology_text("en", "source"))
        self.assertNotEqual(apology_text("te"), apology_text("hi"))
        self.assertFalse(has_apology("Hello! How can I help?"))

    def test_correction_apology_localised(self):
        correction = Correction(
            original_request="write Lokesh name in Telugu text",
            previous_answer="लोकेश", wrong_language="hi",
            desired_language="te", note="that is hindi")
        self.assertEqual(correction.reason, "script")
        self.assertTrue(correction.apology("en").startswith(
            "Oh sorry! I made a mistake"))
        self.assertTrue(correction.apology("te").startswith(
            apology_text("te", "script")))
        source = Correction(
            original_request="q", previous_answer="a",
            note="wrong source")
        self.assertEqual(source.reason, "source")
        self.assertIn("wrong source", source.apology("en"))


class CorrectionAnswers(unittest.TestCase):
    def test_exact_lokesh_natural_opening(self):
        second = answer_question(
            retriever(), "that is hindi", use_llm=False,
            history=HISTORY)
        self.assertTrue(second.text.startswith(
            "Oh sorry! I made a mistake — let me fix that."))
        self.assertIn("లోకేష్", second.text)
        self.assertTrue(second.correction)
        self.assertTrue(second.verification["passed"])

    def test_wrong_source_correction_apologises(self):
        history = [
            {"role": "user",
             "content": "What is the capital of France?"},
            {"role": "assistant",
             "content": "Berlin is the capital. [1]"},
        ]
        answer = answer_question(
            retriever(), "wrong source", use_llm=False,
            history=history)
        self.assertTrue(answer.text.startswith(
            "Oh sorry! I made a mistake"))
        self.assertIn("wrong source", answer.text)
        self.assertTrue(answer.correction)


class VerificationSelfCorrection(unittest.TestCase):
    def test_wrong_script_self_corrects_with_apology(self):
        wrong = Answer(
            question="write Lokesh name in Telugu text",
            text="लोकेश", confidence=1.0, abstained=False,
            mode="general-ai")
        with mock.patch.object(
                answer_module, "_answer_question_routed",
                return_value=wrong):
            answer = answer_question(
                retriever(), "write Lokesh name in Telugu text",
                use_llm=False)
        self.assertTrue(answer.self_corrected)
        self.assertTrue(answer.text.startswith(
            apology_text("te", "script")))
        self.assertIn("లోకేష్", answer.text)
        self.assertTrue(answer.verification["passed"])

    def test_wrong_source_grounding_apologises(self):
        wrong = Answer(
            question="What is the capital of France?",
            text="Paris is the capital of France and a major "
                 "European city.",
            confidence=0.9, abstained=False, mode="ai",
            citations=[])
        with mock.patch.object(
                answer_module, "_answer_question_routed",
                return_value=wrong):
            answer = answer_question(
                retriever(), "What is the capital of France?",
                use_llm=False)
        self.assertTrue(answer.self_corrected)
        self.assertTrue(answer.abstained)
        self.assertTrue(answer.text.startswith(
            "Oh sorry! I made a mistake"))
        self.assertIn("wrong source", answer.text)

    def test_regen_instruction_demands_apology(self):
        verification = verify_answer(
            question="write Lokesh name in Telugu text",
            answer="लोकेश", language="te")
        instruction = regen_instruction(
            "write Lokesh name in Telugu text", verification, "te")
        self.assertIn(apology_text("te", "script"), instruction)

    def test_health_v141(self):
        app = RagWebApp.from_directories("data/corpus",
                                         "data/datasets")
        health = app.health()
        self.assertEqual(health["version"], "v15.19")
        self.assertTrue(
            health["features"]["natural_self_correction"])


if __name__ == "__main__":
    unittest.main()
