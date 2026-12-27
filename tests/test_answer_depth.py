"""Answer-depth regression: no one-line definitions by default."""
import json
import unittest
from pathlib import Path

from rag.answer import (DEPTH_INSTRUCTION, SYSTEM_PROMPT,
                        answer_question, depth_instruction,
                        general_messages, wants_short_answer)
from rag.images import filter_relevant, wants_images
from rag.ingest import ingest_many
from rag.retrieval import HybridRetriever
from rag.router import SIMPLE_STYLE_PROMPT
from rag.verify import verify_answer

ROOT = Path(__file__).resolve().parent.parent


class TestAnswerDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = HybridRetriever(ingest_many([
            (ROOT / "data" / "corpus", "corpus"),
            (ROOT / "data" / "datasets", "dataset")]))

    def test_werkstudent_hours_detailed(self):
        ans = answer_question(
            self.retriever,
            "How many hours can a Werkstudent work in Germany?",
            use_llm=False)
        self.assertIn("20 hours", ans.text)
        self.assertIn("semester break", ans.text.lower())
        self.assertIn("**Direct answer:**", ans.text)
        self.assertIn("**Explanation:**", ans.text)
        self.assertIn("**Example:**", ans.text)
        self.assertIn("|", ans.text)  # key-points table
        self.assertGreater(len(ans.text), 500)

    def test_short_only_when_asked(self):
        self.assertTrue(wants_short_answer("Explain UPI in one line"))
        self.assertTrue(wants_short_answer("short answer please"))
        self.assertFalse(wants_short_answer("Explain UPI"))
        self.assertIn("brief", depth_instruction("in one line"))
        # v15.9 accuracy-only: depth matches complexity, no extra
        self.assertIn("Accuracy only",
                      depth_instruction("Explain UPI"))

    def test_ai_prompts_instruct_depth(self):
        self.assertIn("Accuracy only", SYSTEM_PROMPT)
        self.assertIn("Depth matches the question",
                      SIMPLE_STYLE_PROMPT)
        msgs = general_messages("Explain UPI", language="en")
        self.assertIn("Accuracy and scope rules",
                      msgs[0]["content"])
        self.assertIn("no extra info", DEPTH_INSTRUCTION)

    def test_verification_quantity_aspect(self):
        bad = verify_answer(
            question="How many hours can a Werkstudent work?",
            answer="A Werkstudent is a working student in Germany.")
        self.assertIn("relevance", bad.failures)
        good = verify_answer(
            question="How many hours can a Werkstudent work?",
            answer="Typically up to 20 hours per week in term.")
        self.assertNotIn("relevance", good.failures)

    def test_images_auto_relevant_only(self):
        self.assertTrue(wants_images(
            "How many hours can a Werkstudent work in Germany?"))
        kept = filter_relevant(
            [{"title": "Students at a university in Berlin"},
             {"title": "Lego feet close up"}],
            "Werkstudent student university Berlin")
        self.assertEqual(len(kept), 1)

    def test_training_examples_detailed(self):
        path = ROOT / "training/data/detailed_answer_examples.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        self.assertGreaterEqual(len(rows), 5)
        detailed = [r for r in rows
                    if "**Direct answer:**" in
                    r["messages"][1]["content"]]
        self.assertGreaterEqual(len(detailed), 3)
        for row in detailed:
            text = row["messages"][1]["content"]
            self.assertIn("**Example:**", text)
            self.assertIn("**Next steps:**", text)


if __name__ == "__main__":
    unittest.main()
