"""v15.4: clean ChatGPT-look UI + server task orchestration.

Prompt -> server detects task -> friendly ask for files ->
confirmation -> backend executes -> download in chat.
Multilanguage replies, Unicode PDF (Telugu/Hindi/German/English
render + extract), all-language OCR routing, hidden features.
"""

import base64
import io
import unittest


def _png(color="red"):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (200, 150), color).save(buf, "PNG")
    return {"filename": f"{color}.png",
            "content_base64": base64.b64encode(buf.getvalue()).decode()}


class TestDetectTask(unittest.TestCase):
    def test_pdf_from_images(self):
        from rag.taskflow import detect_task
        route = detect_task("I need a PDF with my images")
        self.assertEqual(route["tool_id"], "images_to_pdf")
        self.assertEqual(route["requires"], ["files"])

    def test_ocr(self):
        from rag.taskflow import detect_task
        self.assertEqual(detect_task("OCR this image")["tool_id"],
                         "ocr_extract")

    def test_instant_and_questions_not_hijacked(self):
        from rag.taskflow import detect_task
        self.assertIsNone(detect_task("calculate 15% of 200"))
        self.assertIsNone(detect_task("how do I merge a pdf?"))
        self.assertIsNone(detect_task("What is the capital of Germany?"))

    def test_yes_no_multilanguage(self):
        from rag.taskflow import is_no, is_yes
        for yes in ("yes", "yes start", "ja bitte", "haan",
                    "అవును", "ठीक है", "ஆமாம்", "ಹೌದು"):
            self.assertTrue(is_yes(yes), yes)
        for no in ("no", "cancel", "nein", "కాదు", "नहीं"):
            self.assertTrue(is_no(no), no)


class TestUnicodePdf(unittest.TestCase):
    def test_telugu_hindi_german_english_extract(self):
        from pypdf import PdfReader

        from rag.unicode_pdf import available, make_unicode_pdf
        if not available():
            self.skipTest("uharfbuzz/fonts unavailable")
        body = ("తెలుగు పరీక్ష: నమస్కారం\n"
                "हिन्दी परीक्षण: नमस्ते\n"
                "Deutsch: Grüße aus Berlin, Straße\n"
                "English: Hello world")
        pdf = make_unicode_pdf("WiseNtry పరీక్ష", body)
        text = PdfReader(io.BytesIO(pdf)).pages[0].extract_text()
        clean = text.replace("\u200b", "")
        for needle in ("తెలుగు", "నమస్కారం", "हिन्दी", "नमस्ते",
                       "Grüße", "Straße", "Hello world"):
            self.assertIn(needle, clean)

    def test_export_pdf_unicode(self):
        from pypdf import PdfReader

        from rag.features import export_pdf
        pdf = export_pdf("పరీక్ష", "నమస్కారం, మీరు ఎలా ఉన్నారు?")
        text = PdfReader(io.BytesIO(pdf)).pages[0].extract_text()
        self.assertIn("నమస్కారం", text.replace("\u200b", ""))
        self.assertNotIn("????", text)


class TestTaskFlowApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rag.web import RagWebApp
        cls.app = RagWebApp.from_directories("data/corpus",
                                             "data/datasets")

    def ask(self, question, session="taskflow-session-1", **kw):
        status, body = self.app.ask(
            {"question": question, "session_id": session, **kw})
        self.assertEqual(status, 200, body)
        return body

    def test_images_to_pdf_end_to_end(self):
        from pypdf import PdfReader
        body = self.ask("I need a PDF with my images")
        self.assertEqual(body["mode"], "task")
        self.assertEqual(body["task"]["state"], "awaiting_files")
        self.assertIn("send the images", body["answer"])
        self.assertIn("add_files", body["task"]["actions"])
        task_id = body["task"]["id"]
        status, body = self.app.task_files(None, {
            "session_id": "taskflow-session-1", "task_id": task_id,
            "files": [_png("red"), _png("blue")]})
        self.assertEqual(status, 200)
        self.assertEqual(body["task"]["state"],
                         "awaiting_confirmation")
        self.assertIn("Can I start?", body["answer"])
        status, body = self.app.task_confirm(None, {
            "session_id": "taskflow-session-1", "task_id": task_id,
            "confirm": True})
        self.assertEqual(status, 200)
        self.assertEqual(body["task"]["state"], "done")
        self.assertTrue(body["download"]["filename"].endswith(".pdf"))
        pdf = base64.b64decode(body["download"]["content_base64"])
        self.assertEqual(len(PdfReader(io.BytesIO(pdf)).pages), 2)

    def test_confirm_by_chat_yes_and_cancel(self):
        body = self.ask("merge pdf", session="taskflow-session-2")
        self.assertEqual(body["task"]["state"], "awaiting_files")
        body = self.ask("yes", session="taskflow-session-2")
        # No files yet: still waiting, never fakes a result.
        self.assertEqual(body["task"]["state"], "awaiting_files")
        body = self.ask("cancel", session="taskflow-session-2")
        self.assertEqual(body["task"]["state"], "cancelled")

    def test_telugu_prompt_telugu_reply(self):
        body = self.ask("నా చిత్రాలతో PDF కావాలి images pdf",
                        session="taskflow-session-3")
        self.assertEqual(body["task"]["language"], "te")
        self.assertIn("చిత్రాలు", body["answer"])
        self.ask("cancel", session="taskflow-session-3")

    def test_ocr_task_unicode_pdf(self):
        from pypdf import PdfReader
        body = self.ask("OCR this image", session="taskflow-session-4")
        task_id = body["task"]["id"]
        self.assertIn("tel", body["task"]["ocr_languages"])
        self.assertIn("deu", body["task"]["ocr_languages"])
        status, body = self.app.task_files(None, {
            "session_id": "taskflow-session-4", "task_id": task_id,
            "ocr_text": "నమస్కారం మొత్తం ₹500"})
        self.assertEqual(body["task"]["state"],
                         "awaiting_confirmation")
        status, body = self.app.task_confirm(None, {
            "session_id": "taskflow-session-4", "task_id": task_id,
            "confirm": True})
        self.assertEqual(body["task"]["state"], "done")
        pdf = base64.b64decode(body["download"]["content_base64"])
        text = PdfReader(io.BytesIO(pdf)).pages[0].extract_text()
        self.assertIn("నమస్కారం", text.replace("\u200b", ""))

    def test_instant_calculator_unchanged(self):
        body = self.ask("calculate 15% of 200",
                        session="taskflow-session-5")
        self.assertEqual(body["mode"], "tool")
        self.assertIn("30", body["answer"])

    def test_task_isolation_between_sessions(self):
        body = self.ask("merge pdf", session="taskflow-session-6")
        task_id = body["task"]["id"]
        status, _ = self.app.task_confirm(None, {
            "session_id": "taskflow-session-7", "task_id": task_id,
            "confirm": True})
        self.assertEqual(status, 404)
        self.ask("cancel", session="taskflow-session-6")


class TestCleanUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rag.ui import INDEX_HTML
        cls.html = INDEX_HTML

    def test_features_hidden_behind_more_and_plus(self):
        self.assertIn("wisentry-more-btn", self.html)
        self.assertIn("body.wisentry-more", self.html)
        self.assertIn("wisentry-menu-tools", self.html)
        self.assertIn("Make PDF from images", self.html)
        self.assertIn(".empty .cards", self.html)

    def test_task_actions_and_ocr_languages(self):
        self.assertIn("/api/task/files", self.html)
        self.assertIn("/api/task/confirm", self.html)
        self.assertIn(
            "eng+deu+hin+tel+tam+kan+mal+mar+ben+guj+pan+ori+urd"
            "+asm+san", self.html)
        self.assertIn("task-actions", self.html)

    def test_no_emojis_in_task_ui(self):
        from rag.task_ui import TASK_UI_SNIPPET
        for ch in TASK_UI_SNIPPET:
            self.assertLess(ord(ch), 0x1F000, repr(ch))


if __name__ == "__main__":
    unittest.main()
