"""v15.9 accuracy-only scope guard + speed + ChatGPT patterns."""
import time
import unittest
from unittest.mock import patch

from rag.scope import (SCOPE_PROMPT, is_simple_question,
                       prune_answer, scope_issues)
from rag.verify import verify_answer
from rag.router import PERSONA_SYSTEM_PROMPT, classify
from rag.answer import DEPTH_INSTRUCTION, general_messages
from rag.ui import INDEX_HTML


class ScopeGuard(unittest.TestCase):
    def test_prompt_in_persona_and_depth(self):
        self.assertIn("Accuracy and scope rules",
                      PERSONA_SYSTEM_PROMPT)
        self.assertIn("no extra info", DEPTH_INSTRUCTION)
        self.assertNotIn("Detailed by default",
                         PERSONA_SYSTEM_PROMPT)

    def test_simple_vs_complex(self):
        self.assertTrue(is_simple_question(
            "What is the capital of France?"))
        self.assertFalse(is_simple_question(
            "Compare UPI alternatives in India in detail"))
        self.assertFalse(is_simple_question(
            "Explain photosynthesis step by step"))

    def test_prune_filler_and_boilerplate(self):
        ans = ("Great question! Paris is the capital of France.\n\n"
               "**Next steps**\nBook a flight and visit museums.")
        out = prune_answer("What is the capital of France?", ans)
        self.assertEqual(out, "Paris is the capital of France.")

    def test_prune_instruction_excess(self):
        self.assertEqual(
            prune_answer("Explain UPI in one sentence",
                         "UPI is instant payment. It uses apps. "
                         "Banks settle it."),
            "UPI is instant payment.")
        self.assertNotIn("#", prune_answer(
            "Explain UPI, no headings", "## UPI\nInstant payment."))
        self.assertNotIn("😊", prune_answer(
            "Explain UPI, no emojis", "UPI is instant 😊"))
        self.assertEqual(
            prune_answer("Give JSON only for UPI",
                         'Here: {"name": "UPI"} done'),
            '{"name": "UPI"}')

    def test_prune_invalid_citations(self):
        out = prune_answer("research UPI", "UPI is instant [1] "
                           "and free [9].", "research",
                           max_citation=2)
        self.assertIn("[1]", out)
        self.assertNotIn("[9]", out)

    def test_scope_issues_offtopic_and_extra(self):
        issues = scope_issues(
            "What is the capital of France?",
            "Paris is the capital.\n\n**History**\n"
            "Long unrelated text follows here with many words "
            "about cooking recipes and football matches and "
            "movie reviews from last summer season everywhere.")
        self.assertTrue(any("Unsolicited" in i or "unrelated" in i
                            for i in issues), issues)
        self.assertEqual(scope_issues(
            "What is the capital of France?",
            "Paris is the capital of France."), [])

    def test_verify_scope_failure(self):
        v = verify_answer(
            question="What is the capital of France?",
            answer="Paris.\n\n**Next steps**\nVisit soon.",
            intent="general")
        self.assertIn("scope", v.failures)
        ok = verify_answer(
            question="What is the capital of France?",
            answer="Paris is the capital of France.",
            intent="general")
        self.assertNotIn("scope", ok.failures)

    def test_creative_exempt(self):
        self.assertEqual(scope_issues(
            "Write a poem about rain",
            "Rain falls soft on roofs tonight,\n"
            "silver threads in fading light.",
            "creative"), [])


class SpeedAndResearch(unittest.TestCase):
    def test_no_ai_suggestions_call(self):
        import inspect
        from rag import web
        src = inspect.getsource(web.RagWebApp._body_from_answer)
        self.assertNotIn("ai_suggestions(", src)

    def test_parallel_research_and_instant_cap(self):
        import inspect
        from rag import web
        src = inspect.getsource(web.RagWebApp._research_answer)
        self.assertIn("ThreadPoolExecutor", src)
        self.assertIn("instant", src)
        self.assertIn("filter_sources", src)

    def test_search_cache(self):
        from rag import webresearch
        webresearch._CACHE.clear()
        calls = []

        def opener(req, timeout=None):
            calls.append(1)
            raise OSError("offline")
        # failure not cached; success path cached via direct seed
        webresearch._CACHE[("upi", 5, "en")] = (
            time.time(), [{"title": "UPI", "url": "https://x",
                           "snippet": "s", "source": "en.wikipedia.org"}])
        out = webresearch.search_sources("UPI")
        self.assertEqual(out[0]["title"], "UPI")
        self.assertEqual(calls, [])


class ChatGPTPatterns(unittest.TestCase):
    def test_ui_patterns(self):
        for marker in ("cite-pill", "sources-btn", "instant-pill",
                       "instant-btn", "wisentry_speed", "Sources · ",
                       "position:sticky"):
            self.assertIn(marker, INDEX_HTML, marker)
        # no emoji icons in UI chrome
        self.assertNotIn("⚡", INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
