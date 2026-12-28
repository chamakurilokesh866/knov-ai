import unittest
from unittest.mock import patch

from rag.ui import INDEX_HTML
from rag.web import RagWebApp


class TestWiseNtryRealFeatures(unittest.TestCase):
    def setUp(self):
        self.app = RagWebApp.__new__(RagWebApp)

    def test_doc_compare_endpoint(self):
        status, body = self.app.doc_compare(None, {
            "text_a": "Total ₹100\nDate 2026-01-01",
            "text_b": "Total ₹200\nDate 2026-01-02"})
        self.assertEqual(status, 200)
        self.assertIn("similarity_pct", body["compare"])
        self.assertTrue(body["compare"]["changed_values"])

    def test_extract_fields_endpoint(self):
        status, body = self.app.extract_fields_tool(None, {
            "text": "Invoice INV-42 Date 15/01/2026 Total ₹12,500"})
        self.assertEqual(status, 200)
        self.assertEqual(body["fields"]["invoice_number"], "INV-42")
        self.assertEqual(body["fields"]["total"]["amount"], 12500.0)

    def test_table_endpoint(self):
        status, body = self.app.table_analyze(None, {
            "text": "name,marks\nAsha,90\nRavi,\nMeena,80"})
        self.assertEqual(status, 200)
        self.assertEqual(body["table"]["rows"], 3)
        self.assertEqual(body["table"]["missing_cells"], 1)

    def test_research_sources_endpoint_numbered(self):
        fake = [{"title": "ISRO", "url": "https://en.wikipedia.org/wiki/ISRO",
                 "snippet": "Indian space agency", "source": "en.wikipedia.org"}]
        with patch("rag.web.search_sources", return_value=fake):
            status, body = self.app.research_sources(
                None, {"question": "ISRO", "language": "xx"})
        self.assertEqual(status, 200)
        self.assertEqual(body["sources"][0]["number"], 1)

    def test_validation(self):
        self.assertEqual(self.app.doc_compare(None, {})[0], 400)
        self.assertEqual(self.app.extract_fields_tool(None, {})[0], 400)
        self.assertEqual(self.app.table_analyze(None, {})[0], 400)
        self.assertEqual(self.app.research_sources(None, {})[0], 400)

    def test_ui_real_audio_custom_tools(self):
        for marker in ("MediaRecorder", "getUserMedia", "SpeechRecognition",
                       "speechSynthesis", "wisentry_custom_assistants",
                       "/api/doc-compare", "/api/extract-fields",
                       "/api/table-analyze", "/api/research-sources"):
            self.assertIn(marker, INDEX_HTML)
        self.assertNotIn("Audio Studio · Coming soon", INDEX_HTML)
        self.assertNotIn("Custom Assistants · Coming soon", INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
