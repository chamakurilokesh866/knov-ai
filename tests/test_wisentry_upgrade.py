"""WiseNtry AI app upgrade: deterministic-first, multi-part
research, version single-source, specialist ready handlers."""
import unittest
from unittest.mock import patch

from rag import __version__
from rag import answer as answer_mod
from rag.ingest import Chunk
from rag.offline_fallback import (instruction_answer,
                                  recognised_offline_answer)
from rag.research_relevance import (filter_sources, synthesize,
                                    understand_query)
from rag.scope import missing_parts, split_multipart
from rag.specialist_tools import (document_qa_extractive,
                                  invoice_arithmetic,
                                  registry_summary_internal,
                                  route_specialist,
                                  spam_phishing_check, table_stats)
from rag.tools import run_tool, tool_catalog
from rag.version import DISPLAY_VERSION, RELEASE_VERSION

RETRIEVER = None


def retriever():
    global RETRIEVER
    if RETRIEVER is None:
        from rag.retrieval import HybridRetriever
        RETRIEVER = HybridRetriever([Chunk(
            chunk_id="t1", source="t.md", title="T", heading="T",
            text="Placeholder.", index=0)])
    return RETRIEVER


class DeterministicFirstTests(unittest.TestCase):
    def _answer_with_provider(self, prompt):
        calls = []
        config = answer_mod.LLMConfig(
            base_url="http://localhost.invalid/v1", model="sim",
            api_key="sim", provider="sim")

        def fake(config_, messages, **kw):
            calls.append(1)
            return "provider reply"

        with patch.object(answer_mod, "env_llm_config",
                          return_value=config), \
                patch.object(answer_mod, "call_ai", fake), \
                patch.object(answer_mod, "online_answer",
                             return_value=None):
            ans = answer_mod.answer_question(retriever(), prompt)
        return ans, len(calls)

    def test_exact_code_bypasses_provider(self):
        ans, calls = self._answer_with_provider(
            "Write a Python function is_prime(n). Only code.")
        self.assertEqual(calls, 0)
        self.assertIn("def is_prime(n):", ans.text)
        self.assertIn("deterministic", ans.label)
        self.assertIn("not raw model", ans.label)

    def test_strict_instruction_bypasses_provider(self):
        ans, calls = self._answer_with_provider(
            "What is the capital of Japan? Reply with one word only.")
        self.assertEqual((ans.text, calls), ("Tokyo", 0))

    def test_unrecognised_still_uses_provider(self):
        ans, calls = self._answer_with_provider(
            "Write a Python function solve_it(x) that writes a "
            "story about prime numbers.")
        self.assertGreaterEqual(calls, 1)

    def test_loose_factual_not_hijacked(self):
        self.assertIsNone(recognised_offline_answer(
            "Tell me about the capital of Japan and its history "
            "in detail with examples"))


class MultipartTests(unittest.TestCase):
    Q = ("What is the capital of India and when was the "
         "Taj Mahal built?")

    def test_split(self):
        self.assertEqual(split_multipart(self.Q), [
            "What is the capital of India?",
            "When was the Taj Mahal built?"])

    def test_instruction_handler_never_truncates(self):
        self.assertIsNone(instruction_answer(self.Q))

    def test_direct_answer_both_parts_precise(self):
        found = recognised_offline_answer(self.Q)
        self.assertIsNotNone(found)
        text, kind = found
        self.assertEqual(kind, "multipart")
        self.assertIn("capital of India is New Delhi", text)
        self.assertIn("1632-1653", text)
        self.assertIn("1643/1648", text)
        self.assertIn("full complex finished in 1653", text)
        self.assertEqual(missing_parts(self.Q, text), [])

    def test_missing_part_guard(self):
        self.assertTrue(missing_parts(self.Q, "New Delhi only."))

    def test_research_mocked_sources_cited_direct_first(self):
        info = understand_query(self.Q)
        self.assertEqual(len(info.parts), 2)
        self.assertIn("capital India", info.subqueries)
        self.assertIn("Taj Mahal built", info.subqueries)
        candidates = [
            {"title": "New Delhi",
             "url": "https://example.org/new-delhi",
             "snippet": "New Delhi is the capital of India. "
                        "It hosts the national government."},
            {"title": "Taj Mahal",
             "url": "https://example.org/taj",
             "snippet": "The Taj Mahal was built between 1632 "
                        "and 1653; the mausoleum was completed "
                        "in 1643 and the complex in 1653."},
            {"title": "Tripura",
             "url": "https://example.org/tripura",
             "snippet": "Tripura is a state in India."},
        ]
        kept = filter_sources(info, candidates)
        titles = [k["title"] for k in kept]
        self.assertIn("New Delhi", titles)
        self.assertIn("Taj Mahal", titles)
        text = synthesize(info, kept)
        answer_block = text.split("**Evidence**")[0]
        self.assertIn("New Delhi is the capital of India",
                      answer_block)
        self.assertIn("1632", answer_block)
        self.assertIn("1653", answer_block)
        # Citations present and within the kept-source range.
        import re
        cites = [int(c) for c in re.findall(r"\[(\d+)\]",
                                            answer_block)]
        self.assertTrue(cites)
        self.assertTrue(all(1 <= c <= len(kept) for c in cites))


class VersionTests(unittest.TestCase):
    def test_single_source(self):
        self.assertEqual(__version__, RELEASE_VERSION)
        self.assertEqual(DISPLAY_VERSION,
                         "v" + RELEASE_VERSION.rsplit(".", 1)[0])
        self.assertNotEqual(DISPLAY_VERSION, "v14.2")


class SpecialistHandlerTests(unittest.TestCase):
    def test_registry_ready_expansion(self):
        summary = registry_summary_internal()
        self.assertEqual(summary["tools"], 44)
        self.assertEqual(summary["by_readiness"]["ready"], 13)
        self.assertEqual(tool_catalog()["count"], 170)

    def test_invoice_valid_and_invalid(self):
        good = invoice_arithmetic(
            "2 x 500 = 1000\n3 x 200 = 600\nSubtotal: 1600\n"
            "GST (18%): 288\nTotal: 1888")
        self.assertTrue(good["valid"])
        bad = invoice_arithmetic(
            "2 x 500 = 1000\n3 x 200 = 500\nSubtotal: 1600\n"
            "GST (18%): 288\nTotal: 1888")
        self.assertFalse(bad["valid"])
        self.assertGreaterEqual(bad["failed"], 1)
        self.assertTrue(invoice_arithmetic("hello")["abstained"])

    def test_spam_verdicts_and_abstain(self):
        risky = spam_phishing_check(
            "URGENT: verify your account now, share your OTP, "
            "click here http://192.168.1.5/login")
        self.assertEqual(risky["verdict"],
                         "likely_spam_or_phishing")
        self.assertGreaterEqual(risky["confidence"], 0.60)
        ordinary = spam_phishing_check(
            "Hi team, meeting moved to 3pm tomorrow in room 2. "
            "Please bring the printed report with you.")
        self.assertEqual(ordinary["verdict"], "no_strong_signals")
        unsure = spam_phishing_check(
            "Please verify your account details when convenient.")
        self.assertTrue(unsure["abstained"])
        self.assertLess(unsure["confidence"], 0.60)

    def test_table_stats(self):
        result = table_stats("month,sales\nJan,100\nFeb,150\n"
                             "Mar,200")
        self.assertFalse(result["abstained"])
        self.assertEqual(result["columns"]["sales"]["mean"], 150)
        self.assertTrue(table_stats("no table here")["abstained"])

    def test_document_qa_and_abstain(self):
        hit = document_qa_extractive(
            "When does the warranty expire?",
            "The warranty expires on 12 March 2027. "
            "Delivery is free.")
        self.assertFalse(hit["abstained"])
        self.assertIn("12 March 2027", hit["answer"])
        miss = document_qa_extractive(
            "What is the refund policy?",
            "The warranty expires in 2027.")
        self.assertTrue(miss["abstained"])

    def test_routes_run_new_handlers(self):
        route = route_specialist("spam check this message",
                                 ["m.txt"])
        self.assertEqual(route["action"], "run")
        self.assertEqual(route["backend_tool"],
                         "spam_phishing_check")
        out = run_tool({"tool_id": "invoice_validate",
                        "text": "2 x 500 = 1000\n1 x 100 = 100\n"
                                "Subtotal: 1100\nTotal: 1100"})
        self.assertIn("valid", out["data"])


if __name__ == "__main__":
    unittest.main()
