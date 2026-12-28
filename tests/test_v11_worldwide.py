"""WiseNtry v11: worldwide/India-first, auto language, simple
synthesis, minimal composer, image progress, black-image guard."""

import base64
import struct
import unittest
import zlib
from unittest import mock

from rag.imagegen import (
    ImageGenError, generate_image, is_mostly_black,
    validate_image_bytes)
from rag.languages import (
    mentioned_language, resolve_reply_language, suggestions_for)
from rag.router import classify, topic_sources
from rag.ui import INDEX_HTML
from rag.web import RagWebApp
from rag.ingest import Chunk
from rag.retrieval import HybridRetriever


def _png(pixels, w=8, h=8):
    def chunk(kind, data):
        body = kind + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))
    raw = b"".join(
        b"\x00" + b"".join(bytes(pixels(x, y)) for x in range(w))
        for y in range(h))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


GRADIENT = _png(lambda x, y: ((x * 37 + y * 11) % 256,
                              (x * 13 + y * 53) % 256,
                              (x * 91 + y * 7) % 256))
BLACK = _png(lambda x, y: (0, 0, 0))
GRADIENT_B64 = base64.b64encode(GRADIENT).decode()
BLACK_B64 = base64.b64encode(BLACK).decode()


class TestAutoLanguage(unittest.TestCase):
    def test_mentioned_language_wins(self):
        self.assertEqual(
            mentioned_language("Explain UPI, answer in Telugu"), "te")
        self.assertEqual(
            resolve_reply_language(
                "Explain UPI, answer in Telugu", "de"), "te")
        self.assertEqual(
            resolve_reply_language("telugulo cheppu, UPI ante enti?"),
            "te")
        self.assertEqual(
            resolve_reply_language("hindi mein batao, UPI kya hai"),
            "hi")
        self.assertEqual(
            resolve_reply_language("Explain in simple English"), "en")

    def test_default_english_and_script_detection(self):
        self.assertEqual(
            resolve_reply_language("What is UPI?"), "en")
        self.assertEqual(
            resolve_reply_language("What is UPI?", "auto"), "en")
        self.assertEqual(
            resolve_reply_language("మీరు ఎలా ఉన్నారు?"), "te")
        # Picker still honoured when prompt mentions no language.
        self.assertEqual(
            resolve_reply_language("What is UPI?", "hi"), "hi")
        # Bare topic mention is not a reply-language request.
        self.assertIsNone(mentioned_language("Tell me about Hindi cinema"))

    def test_suggestions_india_world(self):
        joined = " ".join(suggestions_for("en"))
        self.assertNotIn("Werkstudent", joined)
        self.assertNotIn("Berlin", joined)


class TestWorldwideRouting(unittest.TestCase):
    def test_india_topics_route_to_india_sources(self):
        sources = topic_sources("How does UPI work in India?")
        self.assertIn("india-and-telangana.md", sources)

    def test_generic_cv_advice_no_upload_ask(self):
        route = classify("How can I improve my CV?")
        self.assertFalse(route.needs_upload)

    def test_own_document_still_needs_upload(self):
        route = classify("Summarise my CV")
        self.assertTrue(route.needs_upload)

    def test_explicit_germany_still_routes(self):
        sources = topic_sources(
            "How many hours can a Werkstudent work in Berlin?")
        self.assertTrue(any("werkstudent" in s or "berlin" in s
                            for s in sources))


class TestBlackImageGuard(unittest.TestCase):
    def test_valid_png_sample(self):
        mime, width, height = validate_image_bytes(GRADIENT)
        self.assertEqual((mime, width, height), ("image/png", 8, 8))
        self.assertFalse(is_mostly_black(GRADIENT))

    def test_black_png_rejected(self):
        self.assertTrue(is_mostly_black(BLACK))
        with self.assertRaises(ImageGenError) as ctx:
            validate_image_bytes(BLACK)
        self.assertEqual(ctx.exception.category, "invalid_image")

    def test_garbage_rejected(self):
        with self.assertRaises(ImageGenError):
            validate_image_bytes(b"hello world, not an image at all!!")

    def test_generate_black_falls_through_chain(self):
        # Explicit model returning a black frame -> invalid_image,
        # so the web layer falls back to retrieved pictures.
        import io
        import json as _json

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, *_a):
                return _json.dumps(
                    {"artifacts": [{"base64": BLACK_B64}]}).encode()

        env = {"IMAGE_API_KEY": "test-key",
               "IMAGE_MODEL": "black-forest-labs/flux.2-klein-4b"}
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch("rag.imagegen.urllib.request.urlopen",
                           return_value=Resp()):
            with self.assertRaises(ImageGenError) as ctx:
                generate_image("a cat with a banana")
        self.assertEqual(ctx.exception.category, "invalid_image")

    def test_generate_valid_png_data_url(self):
        import json as _json

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, *_a):
                # Data-URL prefix + whitespace must be tolerated and
                # re-emitted canonical with sniffed mime.
                messy = "data:image/png;base64," + GRADIENT_B64[:40] \
                    + "\n" + GRADIENT_B64[40:]
                return _json.dumps(
                    {"artifacts": [{"base64": messy}]}).encode()

        env = {"IMAGE_API_KEY": "test-key",
               "IMAGE_MODEL": "black-forest-labs/flux.2-klein-4b"}
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch("rag.imagegen.urllib.request.urlopen",
                           return_value=Resp()):
            result = generate_image("a cat with a banana")
        self.assertTrue(
            result["url"].startswith("data:image/png;base64,"))
        decoded = base64.b64decode(result["url"].split(",", 1)[1])
        self.assertEqual(validate_image_bytes(decoded)[0], "image/png")


class TestMinimalComposerUi(unittest.TestCase):
    def test_composer_only_required_options(self):
        start = INDEX_HTML.index('id="form"')
        composer = INDEX_HTML[start:INDEX_HTML.index("</form>", start)]
        for gone in ('class="toolbar"', 'class="composer-chips"',
                     'id="settings-gear"', 'id="auto-toggle"',
                     'id="reply-language-quick"'):
            self.assertNotIn(gone, composer, gone)
        for kept in ('id="attach-btn"', 'id="model-pill"',
                     'id="mic-btn"', 'id="send-btn"'):
            self.assertIn(kept, composer, kept)
        # Relocated controls still exist once (Settings More tools).
        for moved in ('id="auto-toggle"', 'id="chip-team"',
                      'id="reply-language-quick"', 'id="more-tools-card"'):
            self.assertEqual(INDEX_HTML.count(moved), 1, moved)

    def test_image_placeholder_progress(self):
        for marker in ("Preparing your image", "image-placeholder",
                       "progress", "Queued", "Generating", "Refining"):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_no_germany_defaults_in_ui(self):
        for gone in ("Werkstudent", "Berlin life", "Anmeldung"):
            self.assertNotIn(gone, INDEX_HTML, gone)
        self.assertIn("Auto: replies in your prompt language",
                      INDEX_HTML)


class TestStreamProgressAndHealth(unittest.TestCase):
    def setUp(self):
        chunks = [Chunk("c1", "india.md", "India", "UPI",
                        "UPI is an instant payment system in India "
                        "for bank-to-bank transfers by phone.",
                        0, {})]
        self.app = RagWebApp(HybridRetriever(chunks))

    def test_health_v11_flags(self):
        health = self.app.health()
        features = health["features"]
        for key in ("worldwide", "india_first", "simple_mode",
                    "auto_language", "image_progress"):
            self.assertIs(features[key], True, key)
        self.assertEqual(features["languages"][0], "en")
        self.assertEqual(features["languages"][-1], "de")

    def test_stream_progress_events(self):
        events = list(self.app.ask_stream(
            {"question": "hi", "images": False}))
        kinds = [e["event"] for e in events]
        self.assertEqual(kinds[0], "meta")
        self.assertIn("progress", kinds)
        self.assertEqual(kinds[-1], "done")
        progress = [e["data"] for e in events
                    if e["event"] == "progress"]
        self.assertEqual(progress[-1]["percent"], 100)

    def test_ask_language_from_prompt(self):
        _status, body = self.app.ask({
            "question": "hi, answer in Telugu",
            "reply_language": "auto", "images": False})
        self.assertEqual(body["reply_language"], "te")


if __name__ == "__main__":
    unittest.main()
