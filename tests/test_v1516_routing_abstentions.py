"""v15.16: routing abstentions — general/math/code/doc to model."""
import os
import unittest
from unittest import mock

from rag.answer import _inline_document_answer, _offline_math_answer
from rag.router import classify


class RoutingTests(unittest.TestCase):
    def test_math_prompts_route_to_math(self):
        for q in [
            "Find the value of x satisfying 3x + 33 = 138.",
            "A rectangle is 39 cm long and 6 cm wide. What is its area?",
            "What is the average of 58, 29, 54?",
            "A person weighs 78 kg and is 1.65 m tall. What is their BMI?",
            "A product costs Rs 2500 before GST. GST is 18%. Total?",
            "What is the next number in the sequence 2, 6, 12, 20?",
            "Convert 5 kilometres to metres.",
        ]:
            self.assertEqual(classify(q).intent, "math", q)

    def test_code_outranks_language_math_writing(self):
        for q in [
            "Write a Python function word_count(s) that returns a dict.",
            "Write a Python function gcd2(a, b) for greatest common divisor.",
            "Write a Python function title_words(s) capitalizing each word.",
        ]:
            self.assertEqual(classify(q).intent, "coding", q)

    def test_format_prompts_route_to_general(self):
        for q in [
            'Reply with only a JSON object with keys "city" and "country".',
            "List exactly 3 colours, one bullet point per line.",
            "What is the capital of Japan? Reply with one word only.",
            "Explain gravity in at most 20 words.",
        ]:
            self.assertEqual(classify(q).intent, "general", q)

    def test_document_only_still_document(self):
        self.assertTrue(classify(
            "What is in my document about refunds?").document_only)


class InlineDocumentTests(unittest.TestCase):
    DOC = ("Answer using only the document below. If the answer is "
           "not in the document, say so.\n\nDocument: NexaKart was "
           "founded in 2021 and is headquartered in Kochi. Its "
           "refund policy allows returns within 14 days of "
           "delivery.\n\nQuestion: ")

    def test_answers_from_pasted_document_offline(self):
        q = self.DOC + "Within how many days can a customer return a product to NexaKart?"
        ans = _inline_document_answer(q, classify(q), use_llm=False)
        self.assertFalse(ans.abstained)
        self.assertIn("14 days", ans.text)

    def test_abstains_when_not_in_document(self):
        q = self.DOC + "What is the CEO's salary at NexaKart?"
        ans = _inline_document_answer(q, classify(q), use_llm=False)
        self.assertTrue(ans.abstained)
        self.assertIn("not in the document", ans.text)

    def test_no_inline_document_returns_none(self):
        q = "What is the capital of France?"
        self.assertIsNone(
            _inline_document_answer(q, classify(q), use_llm=False))


class OfflineMathTests(unittest.TestCase):
    def test_calculators(self):
        cases = [
            ("Find x: 3x + 33 = 138", "35"),
            ("A rectangle is 39 cm long and 6 cm wide. What is its area in sq cm?", "234"),
            ("What is the average of 58, 29, 54, 69, 43?", "50.6"),
            ("A product costs Rs 2500 before GST. GST is 18%. What is the total price including GST in rupees?", "2,950"),
            ("A person weighs 78 kg and is 1.65 m tall. What is their BMI (kg/m^2), to one decimal place?", "28.7"),
            ("What is 9^3?", "729"),
        ]
        for q, expected in cases:
            out = _offline_math_answer(q)
            self.assertIsNotNone(out, q)
            self.assertIn(expected, out, q)


if __name__ == "__main__":
    unittest.main()
