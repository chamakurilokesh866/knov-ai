"""v15.17: no canned is_prime, no unavailable instruction replies.

Offline fallback must return the function that was asked for
(renamed names/params included), abstain honestly on unknown code,
and execute strict-format instructions deterministically.
"""
import json
import unittest

from rag.answer import _coding_template, _offline_chat_fallback
from rag.instructions import extract_instructions
from rag.offline_fallback import (
    coding_template, instruction_answer, python_snippet)
from rag.router import classify


def _run(snippet: str, call: str):
    code = snippet.split("```python\n", 1)[1].rsplit("\n```", 1)[0]
    namespace: dict = {}
    exec(code, namespace)  # noqa: S102 - our own generated snippet
    return eval(call, namespace)  # noqa: S307


class CodingFallbackTests(unittest.TestCase):
    def test_asked_function_is_returned_and_correct(self):
        cases = [
            ("Write a Python function fib(n) returning the n-th "
             "Fibonacci number. Only code.", "fib(10)", 55),
            ("Write a Python function count_vowels(s) counting vowels.",
             "count_vowels('Hyderabad')", 3),
            ("Write a Python function factorial(n).", "factorial(5)", 120),
            ("Write a Python function sum_even(nums).",
             "sum_even([1, 2, 3, 4])", 6),
            ("Write a Python function gcd2(a, b) greatest common divisor.",
             "gcd2(12, 18)", 6),
            ("Write a Python function word_count(s) dict of counts.",
             "word_count('a b a')", {"a": 2, "b": 1}),
            ("Write a Python function binary_search(nums, target).",
             "binary_search([1, 3, 5], 3)", 1),
            ("Write a Python function caesar(s, shift) shift letters.",
             "caesar('xyz', 2)", "zab"),
            ("Write a Python function two_sum(nums, target).",
             "two_sum([2, 7, 11], 9)", (0, 1)),
            ("Write a Python function rotate_left(items, k).",
             "rotate_left([1, 2, 3], 4)", [2, 3, 1]),
            ("Write a Python function second_largest(nums).",
             "second_largest([5, 5, 3])", 3),
            ("Write a Python function running_total(nums).",
             "running_total([1, 2, 3])", [1, 3, 6]),
        ]
        for question, call, expected in cases:
            snippet = python_snippet(question)
            self.assertIsNotNone(snippet, question)
            self.assertNotIn("is_prime", snippet, question)
            self.assertEqual(_run(snippet, call), expected, question)

    def test_renamed_name_and_params(self):
        snippet = python_snippet(
            "Write a Python function check_prime(x) that returns "
            "True if x is prime.")
        self.assertIn("def check_prime(x):", snippet)
        self.assertTrue(_run(snippet, "check_prime(7)"))
        self.assertFalse(_run(snippet, "check_prime(8)"))

    def test_prime_only_when_asked(self):
        snippet = python_snippet(
            "Write a Python function is_prime(n) prime check.")
        self.assertIn("def is_prime(n):", snippet)
        self.assertTrue(_run(snippet, "is_prime(29)"))

    def test_unknown_code_never_canned(self):
        question = ("Write a Python function solve_puzzle(board) that "
                    "solves my custom puzzle format.")
        self.assertIsNone(python_snippet(question))
        self.assertIsNone(coding_template(question))
        self.assertIsNone(_coding_template(question))

    def test_unknown_sql_js_not_canned(self):
        self.assertIsNone(coding_template(
            "Write a SQL query joining orders to refunds by region."))
        self.assertIsNone(coding_template(
            "Write JavaScript to debounce a resize handler."))


class InstructionFallbackTests(unittest.TestCase):
    def test_json_only_from_stated_facts(self):
        out = instruction_answer(
            'Reply with only a JSON object with keys "city" and '
            '"country" for the capital of Japan. No other text.')
        self.assertEqual(json.loads(out),
                         {"city": "Tokyo", "country": "Japan"})
        out = instruction_answer(
            'Reply with only a JSON object with keys "name" and '
            '"age" for a person named Ananya who is 31. No other text.')
        self.assertEqual(json.loads(out), {"name": "Ananya", "age": 31})

    def test_json_unknown_value_not_invented(self):
        self.assertIsNone(instruction_answer(
            'Reply with only a JSON object with keys "salary" for '
            "the CEO. No other text."))

    def test_exactly_n_bullets(self):
        out = instruction_answer(
            "List exactly 4 colours, one bullet point per line "
            "starting with '- '. No introduction or conclusion.")
        lines = out.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(all(line.startswith("- ") for line in lines))
        out = instruction_answer(
            "Name exactly 2 Indian states, one bullet point per "
            "line starting with '- '. Nothing else.")
        self.assertEqual(len(out.splitlines()), 2)

    def test_one_word_and_only_answers(self):
        self.assertEqual(instruction_answer(
            "What is the capital of France? Reply with one word only."),
            "Paris")
        self.assertEqual(instruction_answer(
            "What is the chemical symbol for silver? "
            "Reply with one word only."), "Ag")
        self.assertEqual(instruction_answer(
            "Name the largest planet. Do not explain anything else."),
            "Jupiter")

    def test_transforms_and_word_cap(self):
        self.assertEqual(instruction_answer(
            "Write the word 'telugu' in all capital letters. "
            "Reply with only that word."), "TELUGU")
        self.assertEqual(instruction_answer(
            "Reply with only the number of letters in the word "
            "'hyderabad'. No other text."), "9")
        out = instruction_answer("Explain gravity in at most 20 words.")
        self.assertLessEqual(len(out.split()), 20)
        self.assertNotIn("unavailable", out.lower())

    def test_correction_one_sentence(self):
        out = instruction_answer(
            "Your previous answer said the capital of Australia is "
            "Sydney. That is wrong. Correct it in one sentence.")
        self.assertIn("Canberra", out)
        self.assertEqual(out.count("."), 1)

    def test_chat_fallback_no_unavailable_for_instructions(self):
        for question in [
            'Reply with only a JSON object with keys "city" and '
            '"country" for the capital of France. No other text.',
            "List exactly 3 colours, one bullet point per line "
            "starting with '- '.",
            "What is the capital of Japan? Reply with one word only.",
        ]:
            answer = _offline_chat_fallback(question, classify(question))
            self.assertNotIn("unavailable", answer.text.lower(), question)
            self.assertFalse(answer.abstained, question)


class InstructionExtractionTests(unittest.TestCase):
    def test_strict_formats_detected(self):
        ins = extract_instructions(
            'Reply with only a JSON object with keys "city". '
            "No other text.")
        self.assertEqual(ins.format, "json")
        self.assertTrue(ins.only)
        ins = extract_instructions(
            "List exactly 5 colours, one bullet point per line "
            "starting with '- '.")
        self.assertEqual(ins.format, "bullets")
        self.assertEqual(ins.count, 5)
        ins = extract_instructions(
            "What is the capital of Japan? Reply with one word only.")
        self.assertEqual(ins.words, 1)
        self.assertTrue(ins.only)
        ins = extract_instructions("Explain gravity in at most 20 words.")
        self.assertEqual(ins.words, 20)


if __name__ == "__main__":
    unittest.main()
