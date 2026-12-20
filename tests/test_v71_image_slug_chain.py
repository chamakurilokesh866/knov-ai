"""Knov v7.1: NVIDIA image slug chain.

Live error: model_not_found (404) for
black-forest-labs/flux.1-schnell. The default config must walk
flux.1-schnell -> flux1-schnell -> stable-diffusion-3.5-large ->
stable-diffusion-xl -> flux.1-dev, remember the working slug
in-process, and expose attempted/working slugs in health.
All provider calls are mocked.
"""

import json
import os
import unittest
import urllib.error
from unittest import mock

from rag.imagegen import (
    NVIDIA_MODEL_CHAIN,
    ImageGenError,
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
EXPECTED_CHAIN = [
    "black-forest-labs/flux.2-klein-4b",
    "black-forest-labs/flux_1-schnell",
    "black-forest-labs/flux.1-schnell",
    "black-forest-labs/flux-3-image-klein",
    "qwen/qwen-image",
    "stabilityai/stable-diffusion-3.5-large",
    "stabilityai/stable-diffusion-3_5-large",
    "black-forest-labs/flux_1-dev",
]


class _FakeResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode()

    def read(self, _n=-1):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(request, code):
    return urllib.error.HTTPError(request.full_url, code, "err", {}, None)


class SlugChainBase(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        os.environ["NVIDIA_API_KEY"] = "nvapi-secret"
        reset_image_slug_state()

    def tearDown(self):
        reset_image_slug_state()
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class TestSlugChain(SlugChainBase):
    def test_chain_order(self):
        self.assertEqual(list(NVIDIA_MODEL_CHAIN), EXPECTED_CHAIN)
        status = image_status()
        self.assertEqual(status["candidate_models"], EXPECTED_CHAIN)
        self.assertIsNone(status["working_model"])
        self.assertEqual(status["attempted_models"], [])

    def test_404_then_success_on_schnell(self):
        urls, payloads = [], []

        def fake_urlopen(request, timeout=None):
            urls.append(request.full_url)
            payloads.append(json.loads(request.data.decode()))
            if request.full_url.endswith("flux.2-klein-4b"):
                raise _http_error(request, 404)
            return _FakeResponse({"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            result = generate_image("a cat in Berlin")
        self.assertEqual([u.rsplit("/genai/", 1)[1] for u in urls],
                         EXPECTED_CHAIN[:2])
        self.assertEqual(payloads[0]["steps"], 4)
        self.assertNotIn("image", payloads[0])
        self.assertEqual(result["model"],
                         "black-forest-labs/flux_1-schnell")
        self.assertEqual(result["working_model"],
                         "black-forest-labs/flux_1-schnell")
        self.assertEqual(result["attempted_models"], EXPECTED_CHAIN[:2])
        status = image_status()
        self.assertEqual(status["working_model"],
                         "black-forest-labs/flux_1-schnell")
        self.assertEqual(status["attempted_models"], EXPECTED_CHAIN[:2])
        self.assertNotIn("nvapi-secret", json.dumps(status))

    def test_working_slug_tried_first_next_time(self):
        calls = []

        def fake_urlopen(request, timeout=None):
            calls.append(request.full_url)
            if request.full_url.endswith("flux.2-klein-4b"):
                raise _http_error(request, 410)  # retired = not found
            return _FakeResponse({"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            generate_image("a cat")
            calls.clear()
            result = generate_image("a dog")
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].endswith("flux_1-schnell"))
        self.assertEqual(result["model"],
                         "black-forest-labs/flux_1-schnell")

    def test_walks_full_chain_to_flux_dev(self):
        urls, payloads = [], {}

        def fake_urlopen(request, timeout=None):
            slug = request.full_url.rsplit("/genai/", 1)[1]
            urls.append(slug)
            payloads[slug] = json.loads(request.data.decode())
            if slug != EXPECTED_CHAIN[-1]:
                raise _http_error(request, 404)
            return _FakeResponse({"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            result = generate_image("a cat")
        self.assertEqual(urls, EXPECTED_CHAIN)
        self.assertEqual(result["model"], "black-forest-labs/flux_1-dev")
        self.assertEqual(payloads["qwen/qwen-image"]["prompt"], "a cat")
        self.assertEqual(
            payloads["black-forest-labs/flux_1-schnell"]["cfg_scale"], 0)
        self.assertEqual(
            payloads["stabilityai/stable-diffusion-3.5-large"]
            ["aspect_ratio"], "1:1")
        self.assertEqual(payloads["black-forest-labs/flux_1-dev"]
                         ["cfg_scale"], 5)
        self.assertEqual(image_status()["attempted_models"],
                         EXPECTED_CHAIN)

    def test_all_404_raises_model_not_found(self):
        def fake_urlopen(request, timeout=None):
            raise _http_error(request, 404)

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            with self.assertRaises(ImageGenError) as ctx:
                generate_image("a cat")
        self.assertEqual(ctx.exception.category, "model_not_found")
        self.assertEqual(ctx.exception.http_status, 404)
        self.assertEqual(image_status()["attempted_models"],
                         EXPECTED_CHAIN)
        self.assertIsNone(image_status()["working_model"])

    def test_auth_and_rate_limit_stop_chain(self):
        for code, category in ((401, "auth"), (429, "rate_limited")):
            reset_image_slug_state()
            urls = []

            def fake_urlopen(request, timeout=None):
                urls.append(request.full_url)
                raise _http_error(request, code)

            with mock.patch("rag.imagegen.urllib.request.urlopen",
                            fake_urlopen):
                with self.assertRaises(ImageGenError) as ctx:
                    generate_image("a cat")
            self.assertEqual(ctx.exception.category, category)
            self.assertEqual(len(urls), 1)

    def test_explicit_model_respected_exactly(self):
        os.environ["IMAGE_MODEL"] = "black-forest-labs/flux.1-schnell"
        urls = []

        def fake_urlopen(request, timeout=None):
            urls.append(request.full_url)
            raise _http_error(request, 404)

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            with self.assertRaises(ImageGenError):
                generate_image("a cat")
        self.assertEqual(len(urls), 1)
        self.assertEqual(image_status()["candidate_models"],
                         ["black-forest-labs/flux.1-schnell"])

    def test_health_shows_attempted_and_working(self):
        chunks = [Chunk("c1", "berlin.md", "Berlin", "Capital",
                        "Berlin is the capital of Germany.", 0, {})]
        app = RagWebApp(HybridRetriever(chunks),
                        db_store=SqliteStore(":memory:"))

        def fake_urlopen(request, timeout=None):
            if request.full_url.endswith("flux.2-klein-4b"):
                raise _http_error(request, 404)
            return _FakeResponse({"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            status, body = app.ask(
                {"question": "generate an image of a cat",
                 "images": False})
        self.assertEqual(status, 200)
        self.assertEqual(body["image_generation"]["model"],
                         "black-forest-labs/flux_1-schnell")
        features = app.health()["features"]
        self.assertEqual(features["image_generation_working_model"],
                         "black-forest-labs/flux_1-schnell")
        self.assertEqual(features["image_generation_attempted_models"],
                         EXPECTED_CHAIN[:2])
        self.assertEqual(features["image_generation_candidate_models"],
                         EXPECTED_CHAIN)
        self.assertEqual(features["visionmind_engine"],
                         "nvidia-nim:black-forest-labs/flux_1-schnell")
        self.assertNotIn("nvapi-secret", json.dumps(features))


if __name__ == "__main__":
    unittest.main()
