"""WiseNtry v12: studio workspace, pinned/searchable chats,
stop generation, model selector right, honest coming-soon."""
import pathlib
import unittest

from rag.retrieval import HybridRetriever
from rag.ingest import Chunk
from rag.ui import INDEX_HTML
from rag.web import RagWebApp

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestV12Studios(unittest.TestCase):
    def test_sidebar_studios(self):
        for label in ("Research", "Image Studio", "Code Studio",
                      "Design / Poster", "Knowledge Vault", "Agents",
                      "Tools", "Settings", "Pinned &amp; Recent Chats",
                      "Search conversations"):
            self.assertIn(label, INDEX_HTML, label)
        for view in ("research", "image", "code", "design", "agents"):
            self.assertIn(f'data-view="{view}"', INDEX_HTML)
            self.assertIn(f'id="view-{view}"', INDEX_HTML)

    def test_studios_wired_not_fake(self):
        for marker in ('id="studio-research-btn"', 'id="studio-image-btn"',
                       'id="studio-code-btn"', 'id="studio-design-btn"',
                       "data-agent-pick", '"/api/poster"',
                       'studioAsk("researchmind-1b"',
                       'studioAsk("visionmind-1b"',
                       'studioAsk("codemind-1b"'):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_video_honest_audio_custom_real(self):
        self.assertIn("Video Studio · Coming soon", INDEX_HTML)
        self.assertIn("do not fake it", INDEX_HTML)
        for marker in ("Audio Studio", "MediaRecorder", "getUserMedia",
                       "audio-dictate-btn", "audio-speak-btn",
                       "Custom Assistants", "wisentry_active_assistant",
                       "activeAssistantPrefix", "Document Compare",
                       "Invoice / Field Extractor", "Table / CSV Analyzer",
                       "Find cited sources"):
            self.assertIn(marker, INDEX_HTML, marker)
        self.assertNotIn("Audio Studio · Coming soon", INDEX_HTML)
        self.assertNotIn("Custom Assistants · Coming soon", INDEX_HTML)

    def test_model_selector_right_and_stop(self):
        self.assertIn(".composer-row .model-wrap{order:3", INDEX_HTML)
        self.assertIn('id="stop-btn"', INDEX_HTML)
        self.assertIn("askController.abort()", INDEX_HTML)
        self.assertIn('err.name === "AbortError"', INDEX_HTML)
        # stop must not fall through to the /api/ask retry
        self.assertIn('mode: "stopped"', INDEX_HTML)

    def test_pinned_and_search_content(self):
        self.assertIn("wisentry_pinned_chats", INDEX_HTML)
        self.assertIn("togglePinChat", INDEX_HTML)
        self.assertIn("pinned.has(b.id) - pinned.has(a.id)", INDEX_HTML)
        self.assertIn("(c.turns || []).some", INDEX_HTML)

    def test_no_html_comment_trap(self):
        # v10.3 regression guard stays green with new markup/JS.
        script = INDEX_HTML.split("<script>", 2)[-1]
        self.assertNotIn("<!--", script)

    def test_docs_exist(self):
        for name in ("ARCHITECTURE.md", "ROADMAP.md", "DATABASE.md"):
            text = (ROOT / "docs" / name).read_text(encoding="utf-8")
            self.assertGreater(len(text), 800, name)
        arch = (ROOT / "docs" / "ARCHITECTURE.md").read_text(
            encoding="utf-8")
        self.assertIn("never presented as proprietary", arch)
        self.assertIn("€0", arch)

    def test_health_v12_flags(self):
        chunks = [Chunk("c1", "india.md", "India", "UPI",
                        "UPI is an instant payment system in India.",
                        0, {})]
        health = RagWebApp(HybridRetriever(chunks)).health()
        self.assertEqual(health["version"], "v15.19")
        features = health["features"]
        self.assertIn("image", features["studios"])
        self.assertIs(features["pinned_chats"], True)
        self.assertIs(features["stop_generation"], True)
        self.assertIs(features["video_generation"], False)
        self.assertIs(features["audio_studio"], False)


if __name__ == "__main__":
    unittest.main()
