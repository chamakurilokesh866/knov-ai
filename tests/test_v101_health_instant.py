"""v10.1: /api/health is instant even with a hung DB/provider.

Live bug: health did not return, UI stuck on "AI: checking…",
Send disabled. Health must make no blocking network/DB call:
DB ping runs in a background thread (<=0.25s wait), status is
cached, and the UI treats health as informational only.
"""
import time
import unittest

from rag.ingest import Chunk
from rag.retrieval import HybridRetriever
from rag.ui import INDEX_HTML as HTML
from rag.web import RagWebApp


class SlowDb:
    kind = "supabase"

    def ping(self):
        time.sleep(5)  # hung Supabase / provider probe
        return True


def make_app(db):
    chunks = [Chunk("c1", "berlin.md", "Berlin", "Capital",
                    "Berlin is the capital of Germany.", 0, {})]
    return RagWebApp(HybridRetriever(chunks), db_store=db)


class TestHealthInstant(unittest.TestCase):
    def test_health_under_1s_with_slow_db(self):
        app = make_app(SlowDb())
        start = time.monotonic()
        health = app.health()
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 1.0)
        self.assertEqual(health["status"], "ok")
        self.assertIn(health["features"]["db_status"],
                      ("unknown", "ok"))
        self.assertIs(health["features"]["health_instant"], True)
        # Second call also instant (cached / ping still running).
        start = time.monotonic()
        app.health()
        self.assertLess(time.monotonic() - start, 1.0)

    def test_fast_db_still_reports_ok_immediately(self):
        class FastDb:
            kind = "sqlite"

            def ping(self):
                return True

        features = make_app(FastDb()).health()["features"]
        self.assertEqual(features["db_status"], "ok")

    def test_ui_health_informational_send_default_enabled(self):
        self.assertNotIn("AI: checking", HTML)
        self.assertIn("AI: ready", HTML)
        self.assertIn("controller.abort(), 3000", HTML)
        self.assertNotIn('<button id="send-btn" type="submit" disabled',
                         HTML)
        # Send governed by text/asking only, never by health.
        self.assertIn(
            "sendBtn.disabled = asking || !q.value.trim();", HTML)


if __name__ == "__main__":
    unittest.main()
