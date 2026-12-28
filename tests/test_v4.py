"""WiseNtry v4: intent routing, auto sources, AI fallback/diagnostics,
general answers, image intent, reference-design UI."""

import io
import json
import os
import unittest
import urllib.error
from unittest import mock

from rag.answer import ai_status, reset_ai_state
from rag.router import classify
from rag.ui import INDEX_HTML
from rag.web import RagWebApp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def full_app():
    return RagWebApp.from_directories(
        os.path.join(ROOT, "data", "corpus"),
        os.path.join(ROOT, "data", "datasets"),
    )


class FakeResponse:
    def __init__(self, payload, content_type="application/json"):
        self._data = payload if isinstance(payload, bytes) \
            else json.dumps(payload).encode()
        self.headers = {"Content-Type": content_type}

    def read(self):
        return self._data

    def __iter__(self):
        return iter(self._data.splitlines(keepends=True))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def http_error(code, body=b"{}"):
    return urllib.error.HTTPError(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        code, "err", {}, io.BytesIO(body),
    )


class V4Base(unittest.TestCase):
    def setUp(self):
        reset_ai_state()
        self.app = full_app()

    def tearDown(self):
        reset_ai_state()


class TestIntentRouting(V4Base):
    def test_greeting_never_abstains(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            status, body = self.app.ask({"question": "hi", "images": False})
        self.assertEqual(status, 200)
        self.assertEqual(body["mode"], "chat")
        self.assertFalse(body["abstained"])
        self.assertEqual(body["route"]["intent"], "greeting")
        self.assertTrue(body["suggestions"])
        self.assertNotIn("Abstained", body["answer"])

    def test_thanks_and_german_greeting(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            _, thanks = self.app.ask({"question": "thanks!", "images": False})
            _, hallo = self.app.ask({"question": "Hallo", "images": False})
            _, wie = self.app.ask({"question": "Wie gehts?", "images": False})
        self.assertEqual(thanks["route"]["intent"], "thanks")
        self.assertFalse(thanks["abstained"])
        self.assertEqual(hallo["mode"], "chat")
        self.assertEqual(hallo["route"]["language"], "de")
        self.assertIn("Hallo", hallo["answer"])
        self.assertEqual(wie["mode"], "chat")

    def test_help_intent(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            _, body = self.app.ask(
                {"question": "what can you do?", "images": False})
        self.assertEqual(body["route"]["intent"], "help")
        self.assertFalse(body["abstained"])

    def test_auto_source_routing(self):
        berlin = classify("How does Anmeldung work in Berlin?")
        self.assertIn("berlin-admin.md", berlin.sources)
        science = classify("Explain photosynthesis and the water cycle")
        self.assertIn("science-and-space.md", science.sources)
        cv = classify("Summarise my CV", has_uploads=True)
        self.assertEqual(cv.intent, "cv")
        self.assertEqual(cv.sources[0], "__uploads__")
        with mock.patch.dict(os.environ, {}, clear=True):
            _, body = self.app.ask({
                "question": "What is the capital of France?",
                "images": False,
            })
        self.assertEqual(body["sources_used"], ["Sources checked"])
        self.assertTrue(body["citations"])

    def test_image_intent_auto_even_toggle_off(self):
        route = classify("Show me pictures of Berlin")
        self.assertEqual(route.intent, "image")
        self.assertTrue(route.wants_images)
        self.assertEqual(route.image_query, "Berlin")
        fake_images = [{
            "title": "Brandenburg Gate", "thumbnail": "https://x/y.jpg",
            "image": "https://x/y.jpg", "source_page": "https://x",
            "attribution": "A", "license": "CC BY", "provider": "Wikimedia",
        }]
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("rag.web.search_images",
                           return_value=fake_images) as search:
            _, body = self.app.ask({
                "question": "Show me pictures of Berlin",
                "images": False,  # toggle off, explicit request wins
            })
        search.assert_called_once()
        self.assertEqual(search.call_args[0][0], "Berlin")
        self.assertEqual(body["images"], fake_images)


class TestGeneralAndDocumentOnly(V4Base):
    def _mock_ai(self, text="A general knowledge answer."):
        def fake_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode())
            if payload.get("stream"):
                sse = (
                    'data: {"choices":[{"delta":{"content":"'
                    + text + '"}}]}\n\ndata: [DONE]\n\n'
                ).encode()
                return FakeResponse(sse, "text/event-stream")
            return FakeResponse(
                {"choices": [{"message": {"content": text}}]})
        return fake_urlopen

    def test_general_question_with_ai_labelled(self):
        env = {"NVIDIA_API_KEY": "test-key"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen",
                           self._mock_ai("Magnus Carlsen won it.")):
            _, body = self.app.ask({
                "question": "Who won the 2024 chess championship in Reykjavik?",
                "images": False,
            })
        self.assertEqual(body["mode"], "general-ai")
        self.assertFalse(body["abstained"])
        self.assertEqual(body["label"],
                         "AI general answer — not from documents")
        self.assertEqual(body["citations"], [])
        self.assertNotIn("test-key", json.dumps(body))

    def test_general_question_without_ai_abstains_honestly(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            _, body = self.app.ask({
                "question": "Who won the 2024 chess championship in Reykjavik?",
                "images": False,
            })
        self.assertTrue(body["abstained"])
        self.assertNotEqual(body["mode"], "general-ai")

    def test_document_only_question_abstains_even_with_ai(self):
        def forbidden(request, timeout=None):
            raise AssertionError("document-only must not call general AI")
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k"}, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", forbidden):
            _, body = self.app.ask({
                "question": "What is the secret launch code in my document?",
                "images": False,
            })
        self.assertNotEqual(body["mode"], "general-ai")
        self.assertIn("upload", body["answer"].lower())

    def test_stream_general_and_chat(self):
        env = {"NVIDIA_API_KEY": "test-key"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen",
                           self._mock_ai("Streamed general answer.")):
            events = list(self.app.ask_stream({
                "question": "Who won the 2024 chess championship in Reykjavik?",
                "images": False,
            }))
        self.assertEqual(events[0]["event"], "meta")
        self.assertIn("route", events[0]["data"])
        done = events[-1]["data"]
        self.assertEqual(done["mode"], "general-ai")
        self.assertIn("Streamed general", done["answer"])
        with mock.patch.dict(os.environ, {}, clear=True):
            events = list(self.app.ask_stream(
                {"question": "hi", "images": False}))
        self.assertEqual(events[-1]["data"]["mode"], "chat")
        self.assertFalse(events[-1]["data"]["abstained"])


class TestAiFallbackDiagnostics(V4Base):
    def test_model_not_found_falls_back_to_next_model(self):
        seen_models = []

        def fake_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode())
            seen_models.append(payload["model"])
            if payload["model"] == "custom-bad-model":
                raise http_error(404, b'{"error":"model not found"}')
            return FakeResponse({"choices": [{"message": {
                "content": "20 hours per week [1]."}}]})

        env = {"NVIDIA_API_KEY": "k", "NVIDIA_MODEL": "custom-bad-model"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", fake_urlopen):
            _, body = self.app.ask({
                "question": "How many hours per week can a Werkstudent work?",
                "images": False,
            })
            status = ai_status()
        self.assertEqual(body["mode"], "ai")
        self.assertEqual(seen_models,
                         ["custom-bad-model", "nvidia/nemotron-3.5-lightning-30b-a3b"])
        self.assertIsNone(status["ai_model"])  # v15.14 generic
        self.assertIsNone(status["last_ai_error"])

    def test_auth_failure_falls_back_with_diagnostic(self):
        def fake_urlopen(request, timeout=None):
            raise http_error(401, b'{"error":"bad key"}')

        env = {"NVIDIA_API_KEY": "secret-key-value"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", fake_urlopen):
            _, body = self.app.ask({
                "question": "How many hours per week can a Werkstudent work?",
                "images": False,
            })
            health = self.app.health()
        self.assertEqual(body["mode"], "extractive")
        self.assertFalse(body["abstained"])
        self.assertEqual(body["ai_error"], "auth")
        self.assertIn("AI unavailable (auth)", body["llm_error"])
        features = health["features"]
        self.assertTrue(features["ai_configured"])
        self.assertEqual(features["ai_status"], "configured")
        self.assertEqual(features["last_ai_error"], "auth")
        self.assertEqual(features["ai_provider"], "third-party")
        self.assertNotIn("secret-key-value", json.dumps(health))
        self.assertNotIn("secret-key-value", json.dumps(body))

    def test_health_not_configured(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            features = self.app.health()["features"]
        self.assertFalse(features["ai_configured"])
        self.assertEqual(features["ai_status"], "not_configured")
        self.assertIsNone(features["last_ai_error"])
        self.assertIsNone(features["ai_model"])


class TestReferenceUi(unittest.TestCase):
    def test_sidebar_reference_elements(self):
        # v15.4: shortcut hints are plain text ("Cmd S"/"Cmd N",
        # top search "Ctrl K"), not symbol glyphs — SVG icons only.
        for marker in (
            'id="chat-search"', "Search", "Cmd S", "New Chat", "Cmd N",
            "Ctrl K",
            "View All History", "Prompt Templates", "Discover",
            "Settings", "Lokesh Chamakuri", "India and the world",
            'id="panel-templates"', 'id="panel-discover"',
            'id="panel-settings"',
        ):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_templates_and_discover_topics(self):
        for marker in (
            "CV summary", "Improve my resume", "Explain simply",
            "Translate any language", "Interview prep",
            "World", "Science", "History", "India",
            "Careers", "Money",
        ):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_composer_pill_gear_disclaimer(self):
        self.assertIn('id="model-pill"', INDEX_HTML)
        self.assertIn("Auto · WiseNtry-1B", INDEX_HTML)
        self.assertNotIn('id="settings-gear"', INDEX_HTML)  # v11 minimal composer
        self.assertIn(
            "WiseNtry-1B can make mistakes. Document answers",
            INDEX_HTML)
        self.assertIn("Auto — everything", INDEX_HTML)

    def test_like_dislike_route_chip_and_shortcuts(self):
        self.assertIn("Like this answer", INDEX_HTML)
        self.assertIn("Dislike this answer", INDEX_HTML)
        self.assertIn("wisentry_feedback", INDEX_HTML)
        self.assertIn("route-chip", INDEX_HTML)
        self.assertIn("sources_used", INDEX_HTML)
        self.assertIn('e.metaKey || e.ctrlKey', INDEX_HTML)
        self.assertIn("general-ai", INDEX_HTML)

    def test_no_key_input_still(self):
        # v6 auth modal password is the only password field.
        self.assertEqual(INDEX_HTML.count('type="password"'), 1)
        self.assertIn('id="auth-modal"', INDEX_HTML)
        self.assertNotIn('id="api-key"', INDEX_HTML)
        self.assertIn("AI: server-configured", INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
