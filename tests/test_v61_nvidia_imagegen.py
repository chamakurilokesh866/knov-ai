"""Knov v6.1: NVIDIA NIM image generation provider.

NVIDIA_API_KEY alone (the chat key) enables FLUX.1-schnell via
POST https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell
returning artifacts[].base64; IMAGE_API_KEY still wins as the
OpenAI-compatible override. All provider calls are mocked.
"""

import json
import os
import unittest
import urllib.error
from unittest import mock

from rag.imagegen import (
    ImageGenError,
    env_image_config,
    generate_image,
    image_status,
    reset_image_slug_state,
)
from rag.ingest import Chunk
from rag.retrieval import HybridRetriever
from rag.web import RagWebApp
from rag.db import SqliteStore

ENV_KEYS = ["IMAGE_API_KEY", "IMAGE_BASE_URL", "IMAGE_MODEL",
            "IMAGE_SIZE", "IMAGE_PROVIDER", "NVIDIA_API_KEY"]


class _FakeResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode()

    def read(self, _n=-1):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class NvidiaImageGenBase(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        reset_image_slug_state()

    def tearDown(self):
        reset_image_slug_state()
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class TestProviderSelection(NvidiaImageGenBase):
    def test_nvidia_key_alone_enables_flux_schnell(self):
        os.environ["NVIDIA_API_KEY"] = "nvapi-secret"
        config = env_image_config()
        self.assertEqual(config.provider, "nvidia-nim")
        self.assertEqual(config.model,
                         "black-forest-labs/flux.2-klein-4b")
        self.assertEqual(config.key_source, "NVIDIA_API_KEY")
        self.assertEqual(config.base_url,
                         "https://ai.api.nvidia.com/v1/genai")
        status = image_status()
        self.assertEqual(status["provider"], "nvidia-nim")
        self.assertNotIn("nvapi-secret", json.dumps(status))

    def test_image_key_primary_nvidia_by_default(self):
        # v8: IMAGE_API_KEY is the primary VisionMind NVIDIA key
        # (same NVIDIA value pasted in Render); NVIDIA_API_KEY is
        # only the fallback. OpenAI needs IMAGE_PROVIDER=openai.
        os.environ["NVIDIA_API_KEY"] = "nvapi-secret"
        os.environ["IMAGE_API_KEY"] = "img-secret"
        config = env_image_config()
        self.assertEqual(config.provider, "nvidia-nim")
        self.assertEqual(config.api_key, "img-secret")
        self.assertEqual(config.key_source, "IMAGE_API_KEY")
        os.environ["IMAGE_PROVIDER"] = "openai"
        config = env_image_config()
        self.assertEqual(config.provider, "openai-compatible")
        self.assertEqual(config.model, "gpt-image-1")

    def test_model_and_base_override(self):
        os.environ["NVIDIA_API_KEY"] = "nvapi-secret"
        os.environ["IMAGE_MODEL"] = "black-forest-labs/flux.1-dev"
        os.environ["IMAGE_BASE_URL"] = "https://nim.example.com/v1/genai"
        os.environ["IMAGE_PROVIDER"] = "nvidia"
        config = env_image_config()
        self.assertEqual(config.model, "black-forest-labs/flux.1-dev")
        self.assertTrue(config.model_explicit)

    def test_bad_model_slug_fails_closed(self):
        os.environ["NVIDIA_API_KEY"] = "nvapi-secret"
        os.environ["IMAGE_MODEL"] = "not-a-slug"
        self.assertIsNone(env_image_config())


class TestNvidiaGenerate(NvidiaImageGenBase):
    def setUp(self):
        super().setUp()
        os.environ["NVIDIA_API_KEY"] = "nvapi-secret"

    def test_flux_schnell_artifacts_base64(self):
        seen = {}

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["auth"] = request.get_header("Authorization")
            seen["payload"] = json.loads(request.data.decode())
            return _FakeResponse(
                {"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg==",
                                "finishReason": "SUCCESS"}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            result = generate_image("a robot in Berlin")
        self.assertEqual(
            seen["url"],
            "https://ai.api.nvidia.com/v1/genai/"
            "black-forest-labs/flux.2-klein-4b")
        self.assertEqual(seen["auth"], "Bearer nvapi-secret")
        # v10.4 fast-first: flux.2-klein-4b, low steps.
        self.assertEqual(seen["payload"]["steps"], 4)
        self.assertNotIn("image", seen["payload"])
        self.assertEqual(seen["payload"]["width"], 1024)
        self.assertTrue(result["generated"])
        self.assertEqual(result["provider"], "nvidia-nim")
        self.assertTrue(result["url"].startswith(
            "data:image/png;base64,"))
        self.assertNotIn("nvapi-secret", json.dumps(result))

    def test_minimal_payload_retry_on_400(self):
        calls = []

        def fake_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode())
            calls.append(payload)
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    request.full_url, 400, "bad", {}, None)
            return _FakeResponse({"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            result = generate_image("a cat")
        # 400 retry uses minimal payload.
        self.assertEqual(calls[1], {"prompt": "a cat"})
        self.assertTrue(result["generated"])

    def test_fallback_to_next_slug_on_provider_error(self):
        urls = []

        def fake_urlopen(request, timeout=None):
            urls.append(request.full_url)
            if "flux.2-klein-4b" in request.full_url:
                raise urllib.error.HTTPError(
                    request.full_url, 500, "err", {}, None)
            return _FakeResponse({"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            result = generate_image("a cat")
        self.assertTrue(urls[-1].endswith(
            "black-forest-labs/flux_1-schnell"))
        self.assertEqual(result["model"],
                         "black-forest-labs/flux_1-schnell")

    def test_explicit_model_has_no_fallback(self):
        os.environ["IMAGE_MODEL"] = "black-forest-labs/flux.1-dev"
        urls = []

        def fake_urlopen(request, timeout=None):
            urls.append(request.full_url)
            raise urllib.error.HTTPError(
                request.full_url, 500, "err", {}, None)

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            with self.assertRaises(ImageGenError) as ctx:
                generate_image("a cat")
        self.assertEqual(ctx.exception.category, "provider_error")
        self.assertEqual(len(urls), 1)

    def test_health_and_ask_via_nvidia(self):
        chunks = [Chunk("c1", "berlin.md", "Berlin", "Capital",
                        "Berlin is the capital of Germany.", 0, {})]
        app = RagWebApp(HybridRetriever(chunks),
                        db_store=SqliteStore(":memory:"))
        features = app.health()["features"]
        self.assertIs(features["image_generation"], True)
        self.assertEqual(features["image_generation_provider"],
                         "nvidia-nim")
        self.assertNotIn("nvapi-secret", json.dumps(features))

        def fake_urlopen(request, timeout=None):
            return _FakeResponse({"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            status, body = app.ask(
                {"question": "generate an image of a cat",
                 "images": False})
        self.assertEqual(status, 200)
        self.assertEqual(body["image_generation"]["status"],
                         "generated")
        self.assertEqual(body["image_generation"]["provider"],
                         "nvidia-nim")
        self.assertTrue(body["generated_images"][0]["generated"])


if __name__ == "__main__":
    unittest.main()


class TestVisionMindAgent(NvidiaImageGenBase):
    """VisionMind-1B: own image agent brand, NVIDIA FLUX engine."""

    def setUp(self):
        super().setUp()
        os.environ["NVIDIA_API_KEY"] = "nvapi-secret"
        chunks = [Chunk("c1", "berlin.md", "Berlin", "Capital",
                        "Berlin is the capital of Germany.", 0, {})]
        self.app = RagWebApp(HybridRetriever(chunks),
                             db_store=SqliteStore(":memory:"))

    def _mock_gen(self):
        def fake_urlopen(request, timeout=None):
            return _FakeResponse({"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]})
        return mock.patch("rag.imagegen.urllib.request.urlopen",
                          fake_urlopen)

    def test_router_resolve_agent(self):
        from rag.router import resolve_agent
        self.assertEqual(resolve_agent("auto", "image_generate"),
                         ("VisionMind-1B", True))
        self.assertEqual(resolve_agent("visionmind-1b", "document"),
                         ("VisionMind-1B", False))
        self.assertEqual(resolve_agent("auto", "coding"),
                         ("CodeMind-1B", True))

    def test_auto_switches_to_visionmind(self):
        with self._mock_gen():
            status, body = self.app.ask(
                {"question": "generate an image of a cat",
                 "model": "auto", "images": False})
        self.assertEqual(status, 200)
        self.assertEqual(body["active_agent"], "VisionMind-1B")
        self.assertTrue(body["auto_switched"])
        self.assertIn("VisionMind-1B", body["answer"])
        self.assertTrue(body["generated_images"][0]["generated"])

    def test_manual_visionmind_description_generates(self):
        with self._mock_gen():
            status, body = self.app.ask(
                {"question": "a cat in Berlin at sunset",
                 "model": "visionmind-1b", "images": False})
        self.assertEqual(body["active_agent"], "VisionMind-1B")
        self.assertFalse(body["auto_switched"])
        self.assertEqual(len(body["generated_images"]), 1)

    def test_manual_visionmind_redirects_questions(self):
        status, body = self.app.ask(
            {"question": "What is the capital of Germany?",
             "model": "visionmind-1b", "images": False})
        self.assertEqual(body["active_agent"], "VisionMind-1B")
        self.assertIn("I only generate images", body["answer"])
        self.assertEqual(body.get("generated_images") or [], [])

    def test_health_agents_and_engine(self):
        features = self.app.health()["features"]
        self.assertIn("VisionMind-1B", features["agents"])
        self.assertEqual(features["visionmind"], "VisionMind-1B")
        self.assertEqual(
            features["visionmind_engine"],
            "nvidia-nim:black-forest-labs/flux.2-klein-4b")
        self.assertNotIn("nvapi-secret", json.dumps(features))

    def test_ui_markers(self):
        from rag.ui import INDEX_HTML
        for marker in ('data-model="visionmind-1b"',
                       'value="visionmind-1b"',
                       "VisionMind-1B",
                       "Image generation agent",
                       "visionmind-engine",
                       "Describe an image for VisionMind-1B",
                       "Auto-switched to "):
            self.assertIn(marker, INDEX_HTML)
