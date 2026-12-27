"""v15.7 research visuals: plan, real source events, chips UI."""
import unittest
from unittest.mock import patch

from rag.ingest import Chunk
from rag.retrieval import HybridRetriever
from rag.ui import INDEX_HTML
from rag.web import RagWebApp, normalize_research_sources, research_plan

SOURCES = [
    {"title": f"Site {i}", "url": f"https://site{i}.example.com/page",
     "snippet": f"Fact {i} about UPI payments in India.",
     "source": f"site{i}.example.com"} for i in range(1, 10)]


class ResearchVisuals(unittest.TestCase):
    def setUp(self):
        chunks = [Chunk("c1", "india.md", "India", "UPI",
                        "UPI is an instant payment system in India.", 0, {})]
        self.app = RagWebApp(HybridRetriever(chunks))

    def test_plan_sentence(self):
        plan = research_plan("compare 20 international products")
        self.assertIn("compare", plan)
        self.assertIn("citations", plan)

    def test_normalize_real_sources_only(self):
        out = normalize_research_sources(
            SOURCES + SOURCES[:1] + [{"title": "x", "url": "javascript:1"}])
        self.assertEqual(len(out), 9)
        self.assertEqual(out[0]["domain"], "site1.example.com")
        self.assertEqual(out[0]["favicon"],
                         "https://site1.example.com/favicon.ico")

    def test_stream_research_events_real_count(self):
        with patch("rag.web.search_sources", return_value=SOURCES), \
                patch("rag.web.perplexity_config", return_value=None), \
                patch("rag.web.env_llm_config", return_value=None):
            events = list(self.app.ask_stream({
                "question": "research compare UPI alternatives in India",
                "model": "researchmind-1b", "images": False}))
        research = [e["data"] for e in events if e["event"] == "research"]
        stages = [r["stage"] for r in research]
        self.assertEqual(stages[0], "planning")
        for stage in ("searching", "reading", "comparing", "writing"):
            self.assertIn(stage, stages)
        reading = [r for r in research if r["stage"] == "reading"][0]
        self.assertEqual(reading["count"], 8)  # v15.8 relevance cap
        self.assertEqual(len(reading["sources"]), 8)
        done = [e["data"] for e in events if e["event"] == "done"][0]
        self.assertEqual(done["research_source_count"], 8)
        self.assertTrue(done["research_plan"])
        self.assertIn("[1]", done["answer"])

    def test_no_sources_no_fake_count(self):
        with patch("rag.web.search_sources", return_value=[]), \
                patch("rag.web.perplexity_config", return_value=None), \
                patch("rag.web.env_llm_config", return_value=None):
            events = list(self.app.ask_stream({
                "question": "research obscure topic xyz",
                "model": "researchmind-1b", "images": False}))
        counts = [e["data"]["count"] for e in events
                  if e["event"] == "research"]
        self.assertTrue(all(c == 0 for c in counts))

    def test_ui_markers(self):
        for marker in ("research-card", "research-plan",
                       "research-spinner", "research-chip",
                       "Searching ", " websites", " more",
                       "linkifyCitations", "updateResearch",
                       'event === "research"'):
            self.assertIn(marker, INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
