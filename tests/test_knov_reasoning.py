"""Reasoning scaffold + arithmetic/completeness verification.

Covers the plan-check-answer system prompts (silent reasoning, no
chain-of-thought leakage), recomputation of explicit arithmetic
claims (equations, percentages, averages, listed totals, unit
conversions), answer-completeness checks (missing parts/formats,
truncation, placeholders), and the hard-failure path that keeps a
proven-wrong total from being presented as correct.
"""
import unittest
from unittest import mock

import rag.answer as answer_module
from rag.answer import (DEPTH_INSTRUCTION, SYSTEM_PROMPT, Answer,
                        answer_question, general_messages)
from rag.ingest import Chunk
from rag.retrieval import HybridRetriever
from rag.router import (CODEMIND_SYSTEM_PROMPT, CODING_SYSTEM_PROMPT,
                        CONVERSATION_SYSTEM_PROMPT,
                        CREATIVE_SYSTEM_PROMPT, GENERAL_SYSTEM_PROMPT,
                        PERSONA_SYSTEM_PROMPT,
                        REASONING_SCAFFOLD_PROMPT, system_prompt_for)
from rag.verify import (arithmetic_issues, completeness_issues,
                        reasoning_leakage_issues, regen_instruction,
                        verify_answer)


class ReasoningScaffoldPrompts(unittest.TestCase):
    def test_scaffold_content(self):
        prompt = REASONING_SCAFFOLD_PROMPT
        self.assertIn("plan-check-answer", prompt)
        self.assertIn("every part of the request", prompt)
        self.assertIn("recomputing any total, percentage", prompt)
        self.assertIn("Never reveal this private reasoning", prompt)
        self.assertIn("chain-of-thought", prompt)
        self.assertIn("<think>", prompt)
        self.assertIn("checkable justification", prompt)
        self.assertIn("state your assumption or ask one focused "
                      "question", prompt)

    def test_scaffold_in_every_answering_prompt(self):
        for prompt in (PERSONA_SYSTEM_PROMPT, GENERAL_SYSTEM_PROMPT,
                       CODING_SYSTEM_PROMPT, CONVERSATION_SYSTEM_PROMPT,
                       CREATIVE_SYSTEM_PROMPT, CODEMIND_SYSTEM_PROMPT,
                       SYSTEM_PROMPT):
            self.assertIn("plan-check-answer", prompt)
        for intent in ("general", "coding", "conversation",
                       "creative", "codemind"):
            self.assertIn("plan-check-answer",
                          system_prompt_for(intent))

    def test_research_path_gets_scaffold_via_general_messages(self):
        messages = general_messages("latest news on UPI",
                                    intent="research")
        self.assertIn("plan-check-answer", messages[0]["content"])
        # Coding prompt already carries it exactly once.
        coding = general_messages("write code", intent="coding")
        self.assertEqual(coding[0]["content"].count(
            "plan-check-answer"), 1)

    def test_coding_prompts_trace_edge_cases(self):
        self.assertIn("edge cases", CODING_SYSTEM_PROMPT)
        self.assertIn("edge cases", CODEMIND_SYSTEM_PROMPT)

    def test_depth_instruction_demands_completeness(self):
        self.assertIn("in the order asked", DEPTH_INSTRUCTION)
        self.assertIn("exactly that count/format", DEPTH_INSTRUCTION)
        self.assertIn("both sides", DEPTH_INSTRUCTION)

    def test_grounded_prompt_checks_evidence(self):
        self.assertIn("Copy numbers", SYSTEM_PROMPT)
        self.assertIn("recompute it from its components",
                      SYSTEM_PROMPT)
        self.assertIn("sources conflict", SYSTEM_PROMPT)


class ArithmeticVerification(unittest.TestCase):
    def assertWrong(self, text):
        self.assertTrue(arithmetic_issues(text), text)

    def assertRight(self, text):
        self.assertEqual(arithmetic_issues(text), [], text)

    def test_equations(self):
        self.assertWrong("2 + 2 = 5")
        self.assertRight("2 + 2 = 4")
        self.assertRight("4 × 5 = 20 hours")
        self.assertWrong("10 + 20 + 30 = 70")
        self.assertWrong("2 + 2 is 5")
        self.assertRight("4 x 5 is 20")
        self.assertWrong("1,00,000 + 50,000 = 2,00,000")
        self.assertRight("1,00,000 + 50,000 = 1,50,000")

    def test_rounding_and_approximation_pass(self):
        self.assertRight("10 / 3 = 3.33")
        self.assertRight("1/3 = 33%")
        self.assertRight("10 / 3 = about 3")
        self.assertWrong("1/3 = 50%")

    def test_percentages(self):
        self.assertWrong("20% of 500 is 60")
        self.assertRight("20% of 500 rupees is 100 rupees")
        self.assertWrong("100 is 20% of 400")
        self.assertWrong("3 out of 5 is 50%")
        self.assertRight("3 out of 5 students is 60%")
        self.assertWrong("from 100 to 150 is a 40% increase")
        self.assertRight("from 100 to 150 is a 50% increase")
        self.assertRight("from 150 to 100 is a 33% decrease")
        self.assertWrong("increased by 40% from 100 to 150")
        self.assertWrong("150 is 40% more than 100")
        self.assertRight("150 is 50% more than 100")

    def test_direction_inconsistency(self):
        issues = arithmetic_issues(
            "from 150 to 100 is a 50% increase")
        self.assertTrue(any("Direction" in i for i in issues),
                        issues)

    def test_average_sum_difference(self):
        self.assertWrong("average of 10, 20 and 30 is 25")
        self.assertRight("average of 10, 20 and 30 is 20")
        self.assertRight("sum of 10, 20 and 30 is 60")
        self.assertWrong("difference of 10 and 4 is 7")

    def test_unit_conversions(self):
        self.assertWrong("2 hours = 100 minutes")
        self.assertRight("120 minutes = 2 hours")
        self.assertRight("1 week = 7 days")
        self.assertWrong("100°C = 200°F")
        self.assertRight("100°C = 212°F")
        # Worked example, not a standalone conversion claim.
        self.assertRight(
            "4 hours a day on 5 days = 20 hours in a lecture "
            "week; more only in semester breaks.")

    def test_listed_totals(self):
        self.assertWrong("Rent: 10000\nFood: 5000\nTotal: 20000")
        self.assertRight("Rent: 10000\nFood: 5000\nTotal: 15000")
        self.assertWrong(
            "- Rent: ₹10,000\n- Food: ₹5,000\nTotal: ₹15,001")
        self.assertWrong(
            "| Item | Cost |\n|---|---|\n| Rent | 100 |\n"
            "| Food | 50 |\n| Total | 200 |")
        self.assertRight(
            "| Item | Cost |\n|---|---|\n| Rent | 100 |\n"
            "| Food | 50 |\n| Total | 150 |")

    def test_nested_subitems_not_double_counted(self):
        self.assertRight(
            "- Housing: 10000\n  - Rent: 8000\n"
            "  - Utilities: 2000\n- Food: 5000\nTotal: 15000")

    def test_code_and_dates_are_not_claims(self):
        self.assertRight(
            "```python\nx = 2 + 2\nprint(5)\n```\n"
            "The code adds numbers.")
        self.assertRight("The plan date is 2026-12-20.")
        self.assertRight("Typically 20 hours [1] per week.")

    def test_verify_answer_arithmetic_check(self):
        bad = verify_answer(question="What is the total cost?",
                            answer="The total cost is 2 + 2 = 5 "
                                   "rupees for the ticket.")
        self.assertIn("arithmetic", bad.failures)
        self.assertFalse(bad.passed)
        good = verify_answer(question="What is the total cost?",
                             answer="The total cost is 2 + 2 = 4 "
                                    "rupees for the ticket.")
        self.assertEqual(good.checks["arithmetic"]["status"],
                         "pass")
        none = verify_answer(question="What is UPI?",
                             answer="UPI is an instant payment "
                                    "system used in India.")
        # No explicit claim: unknown, never a fabricated pass.
        self.assertEqual(none.checks["arithmetic"]["status"],
                         "unknown")


class CompletenessVerification(unittest.TestCase):
    def test_pros_and_cons_both_sides(self):
        issues = completeness_issues(
            "What are the pros and cons of UPI?",
            "Pros: it is fast and cheap for everyday payments.")
        self.assertTrue(any("no cons" in i for i in issues), issues)
        self.assertEqual(completeness_issues(
            "What are the pros and cons of UPI?",
            "Pros: fast and cheap. Cons: needs internet and a "
            "bank account."), [])

    def test_list_count(self):
        issues = completeness_issues(
            "List 5 tips for saving money",
            "- Save first\n- Track spending\n- Cook at home")
        self.assertTrue(any("lists only 3" in i for i in issues),
                        issues)
        self.assertEqual(completeness_issues(
            "List 3 tips for saving money",
            "- Save first\n- Track spending\n- Cook at home"), [])

    def test_requested_formats(self):
        self.assertTrue(completeness_issues(
            "Compare Python and Java in a table",
            "Python and Java are both popular languages."))
        self.assertTrue(completeness_issues(
            "Explain photosynthesis with an example",
            "Photosynthesis converts sunlight into energy in "
            "plant leaves."))
        self.assertTrue(completeness_issues(
            "Explain step by step how to register",
            "You register at the local office with your "
            "documents."))
        self.assertTrue(completeness_issues(
            "Write a Python function to add numbers",
            "You can add numbers with the plus operator."))

    def test_comparison_mentions_both_sides(self):
        issues = completeness_issues(
            "Compare Python and Java",
            "Python is readable and popular for data work, "
            "scripting and automation tasks.")
        self.assertTrue(any("java" in i.lower() for i in issues),
                        issues)

    def test_multi_part_question_missing_part(self):
        question = ("How does photosynthesis work in plants? "
                    "What causes the seasons on Earth?")
        answer = ("Photosynthesis is how plants convert sunlight, "
                  "water and carbon dioxide into oxygen and "
                  "energy-rich sugars inside chloroplasts. " * 3)
        issues = completeness_issues(question, answer)
        self.assertTrue(any("Multi-part" in i for i in issues),
                        issues)

    def test_short_correct_answer_not_punished(self):
        self.assertEqual(completeness_issues(
            "What is the capital of France? "
            "What is the capital of Germany?",
            "Paris and Berlin."), [])

    def test_truncation_and_placeholders(self):
        self.assertTrue(completeness_issues(
            "Explain UPI", "UPI is an instant payment system "
                           "that works with"))
        self.assertTrue(completeness_issues(
            "Write code", "```python\nprint(1)"))
        self.assertTrue(completeness_issues(
            "Draft a letter", "Dear [insert name], thank you."))

    def test_reasoning_leakage(self):
        self.assertTrue(reasoning_leakage_issues(
            "<think>first I should plan</think>The answer is 4."))
        self.assertTrue(reasoning_leakage_issues(
            "Internal reasoning: the user wants a total.\n"
            "The total is 4."))
        # Concise checkable justification is welcome, not leakage.
        self.assertEqual(reasoning_leakage_issues(
            "Working: 2 + 2 = 4, so the total is 4 rupees."), [])
        bad = verify_answer(question="What is the total?",
                            answer="<think>plan</think>4")
        self.assertIn("reasoning", bad.failures)


class RegenAndHardFailure(unittest.TestCase):
    def test_regen_instruction_carries_specifics(self):
        verification = verify_answer(
            question="What is the total cost?",
            answer="The total cost is 2 + 2 = 5 rupees.")
        instruction = regen_instruction(
            "What is the total cost?", verification, "en")
        self.assertIn("arithmetic", instruction)
        self.assertIn("correct value is 4", instruction)
        self.assertIn("plan-check-answer", instruction)
        self.assertIn("Never reveal", instruction)

    def _retriever(self):
        return HybridRetriever([Chunk(
            "c1", "berlin.md", "Berlin", "Capital",
            "Berlin is the capital of Germany.", 0, {})])

    def test_wrong_arithmetic_never_presented_as_correct(self):
        wrong = Answer(
            question="What is the total cost?",
            text="The total cost is 2 + 2 = 5 rupees for the "
                 "ticket.",
            confidence=0.9, abstained=False, mode="general-ai")
        with mock.patch.object(
                answer_module, "_answer_question_routed",
                return_value=wrong):
            answer = answer_question(
                self._retriever(), "What is the total cost?",
                use_llm=False)
        self.assertTrue(answer.abstained)
        self.assertTrue(answer.self_corrected)
        self.assertNotIn("2 + 2 = 5", answer.text)
        self.assertIn("arithmetic", answer.text)

    def test_correct_arithmetic_answer_kept(self):
        right = Answer(
            question="What is the total cost?",
            text="The total cost is 2 + 2 = 4 rupees for the "
                 "ticket.",
            confidence=0.9, abstained=False, mode="general-ai")
        with mock.patch.object(
                answer_module, "_answer_question_routed",
                return_value=right):
            answer = answer_question(
                self._retriever(), "What is the total cost?",
                use_llm=False)
        self.assertFalse(answer.abstained)
        self.assertIn("2 + 2 = 4", answer.text)
        self.assertTrue(answer.verification["passed"])


if __name__ == "__main__":
    unittest.main()
