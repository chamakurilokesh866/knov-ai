"""v10 full-app audit regressions: security + declutter markers."""
import unittest

from rag.features import parse_whatsapp_payload, export_share_card
from rag.ui import INDEX_HTML
from rag.uploads import valid_session_id
from pathlib import Path

from rag.ingest import ingest_many
from rag.retrieval import HybridRetriever
from rag.web import RagWebApp


class TestV10Security(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent.parent
        cls.app = RagWebApp(HybridRetriever(ingest_many([
            (root / "data" / "corpus", "corpus"),
            (root / "data" / "datasets", "dataset")])))

    def test_guest_cannot_claim_user_namespace(self):
        self.assertFalse(valid_session_id("user-100"))
        self.assertFalse(valid_session_id("USER-abc12345"))
        self.assertTrue(valid_session_id("s-abc12345"))
        status, _ = self.app.upload(
            {"session_id": "user-100", "filename": "x.txt",
             "text": "planted"})
        self.assertEqual(status, 400)
        status, _ = self.app.clear_session("user-100")
        self.assertEqual(status, 400)

    def test_health_hides_source_inventory(self):
        health = self.app.health()
        self.assertNotIn("sources", health)
        self.assertTrue(health["features"]["backend_sources_hidden"])

    def test_xray_cannot_extract_builtin_corpus(self):
        status, _ = self.app.xray(
            None, {"source": "applications-and-cv.md"})
        self.assertEqual(status, 400)

    def test_malformed_inputs_are_400_not_500(self):
        self.assertEqual(self.app.ask(
            {"question": "hi", "source": ["x"]})[0], 400)
        self.assertEqual(self.app.compare(
            None, {"question": "hi", "agents": 123})[0], 400)
        self.assertEqual(self.app.compare(
            None, {"question": ["hi"]})[0], 400)
        self.assertEqual(self.app.team(
            None, {"task": ["plan"]})[0], 400)
        self.assertEqual(self.app.export(
            None, {"format": "share_card", "answer": "x",
                   "trust_panel": {"summary": 123}})[0], 200)
        self.assertEqual(parse_whatsapp_payload(
            {"entry": ["boom"]}), [])
        self.assertEqual(parse_whatsapp_payload(
            {"entry": [{"changes": [{"value": {
                "messages": ["boom", {"text": "boom"}]}}]}]}), [])
        self.assertIn("123", export_share_card(
            "q", "a", trust={"summary": 123}))

    def test_upload_text_suffix_validated(self):
        status, _ = self.app.upload(
            {"session_id": "s-abcdefgh", "filename": "evil.exe",
             "text": "hello"})
        self.assertEqual(status, 400)

    def test_whatsapp_no_echo(self):
        status, body = self.app.whatsapp_webhook(
            {"entry": [{"changes": [{"value": {"messages": [
                {"from": "123", "text": {"body": "secret hi"}}]}}]}]})
        self.assertEqual(status, 200)
        self.assertEqual(body["received"], 1)
        self.assertNotIn("messages", body)


class TestV10UiDeclutter(unittest.TestCase):
    def test_mobile_menu_and_tools_nav(self):
        self.assertIn('id="menu-btn"', INDEX_HTML)
        self.assertIn('id="sidebar-close"', INDEX_HTML)
        self.assertIn('data-view="tools" aria-label="Tools"', INDEX_HTML)
        self.assertIn("syncSidebarInert", INDEX_HTML)

    def test_toast_and_no_chat_live_flood(self):
        self.assertIn('id="toast"', INDEX_HTML)
        self.assertNotIn('id="chat" aria-live', INDEX_HTML)
        self.assertIn('id="sr-announcer"', INDEX_HTML)

    def test_honest_labels(self):
        self.assertIn('aria-label="Images toggle"', INDEX_HTML)
        self.assertNotIn("🌐 Web Search", INDEX_HTML)
        self.assertIn("> Uploads</button>", INDEX_HTML)

    def test_composer_never_eats_text(self):
        self.assertIn("your text is kept", INDEX_HTML)
        self.assertIn("askInner", INDEX_HTML)
        self.assertIn("privacyOn", INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
