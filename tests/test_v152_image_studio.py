"""v15.2 Image Studio: options, multi-image, endpoint, UI snippet."""

import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

from rag import imagegen
from rag.imagegen import (
    ImageConfig,
    ImageGenError,
    build_image_prompt,
    generate_images,
    image_options,
)
from rag.ui import INDEX_HTML
from rag.web import RagWebApp, make_handler

PNG_1PX = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


def nvidia_config():
    return ImageConfig(
        base_url="https://ai.api.nvidia.com/v1/genai",
        model="black-forest-labs/flux.2-klein-4b",
        api_key="test-key", provider="nvidia-nim",
        model_explicit=True, key_source="IMAGE_API_KEY")


class OptionsTest(unittest.TestCase):
    def test_catalog(self):
        options = image_options()
        self.assertEqual(options["max_count"], 4)
        self.assertIn("poster", [s["id"] for s in options["styles"]])
        sizes = {s["id"]: s for s in options["sizes"]}
        self.assertEqual(sizes["story"]["aspect"], "9:16")
        self.assertGreater(sizes["story"]["height"],
                           sizes["story"]["width"])

    def test_prompt_composition(self):
        self.assertIn("poster design",
                      build_image_prompt("a cat", "poster"))
        self.assertIn("variation",
                      build_image_prompt("a cat", "natural", "variation"))
        edited = build_image_prompt("a cat", "natural", "edit",
                                     "make it night")
        self.assertIn("make it night", edited)
        self.assertIn("keep everything else", edited)


class GenerateImagesTest(unittest.TestCase):
    def test_count_seed_and_size_payload(self):
        payloads = []

        def fake_post(url, payload, api_key, timeout):
            payloads.append(payload)
            return {"artifacts": [{"base64": PNG_1PX}]}

        # 1px PNG is near-uniform; bypass frame validation here --
        # it is covered by the imagegen validation tests.
        with mock.patch.object(imagegen, "_post_json", fake_post), \
                mock.patch.object(
                    imagegen, "validate_image_bytes",
                    return_value=("image/png", 1, 1)):
            result = generate_images(
                "a cat", count=3, config=nvidia_config(),
                style="cinematic", size_id="story", seed=10)
        self.assertEqual(len(result["images"]), 3)
        self.assertEqual(result["errors"], [])
        self.assertEqual([p["seed"] for p in payloads], [10, 11, 12])
        self.assertEqual(payloads[0]["width"], 720)
        self.assertEqual(payloads[0]["height"], 1280)
        self.assertIn("cinematic", payloads[0]["prompt"])
        self.assertEqual(result["images"][0]["prompt"], "a cat")
        self.assertEqual(result["aspect"], "9:16")

    def test_partial_failure_is_honest(self):
        calls = {"n": 0}

        def flaky(prompt, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise ImageGenError("provider_error")
            return {"url": "data:image/png;base64,x", "prompt": prompt,
                    "generated": True, "provider": "nvidia-nim",
                    "model": "m", "style": "natural",
                    "size_id": "square", "aspect": "1:1",
                    "mode": "create"}

        with mock.patch.object(imagegen, "generate_image", flaky):
            result = generate_images("a cat", count=3,
                                     config=nvidia_config())
        self.assertEqual(len(result["images"]), 2)
        self.assertEqual(result["errors"], ["provider_error"])
        self.assertEqual(result["requested_count"], 3)

    def test_not_configured_raises(self):
        with mock.patch.object(imagegen, "env_image_config",
                               return_value=None):
            with self.assertRaises(ImageGenError) as ctx:
                generate_images("a cat")
        self.assertEqual(ctx.exception.category, "not_configured")


class EndpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = RagWebApp.from_directories("data/corpus", "data/datasets")
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(cls.app))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def post(self, payload):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/image-generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_validation(self):
        status, body = self.post({"prompt": "  "})
        self.assertEqual(status, 400)
        self.assertIn("prompt", body["error"])

    def test_fallback_labelled_retrieved(self):
        retrieved = [{"url": "https://example.org/cat.jpg",
                      "title": "Cat", "credit": "Example / CC BY"}]
        with mock.patch("rag.web.generate_images",
                        side_effect=ImageGenError("not_configured")), \
                mock.patch("rag.web.search_images",
                           return_value=retrieved):
            status, body = self.post(
                {"prompt": "a cat", "style": "poster",
                 "size": "story", "count": 2})
        self.assertEqual(status, 200)
        self.assertFalse(body["generated"])
        self.assertTrue(body["retrieved"])
        self.assertEqual(body["error_category"], "not_configured")
        self.assertFalse(body["images"][0]["generated"])
        self.assertTrue(body["images"][0]["retrieved"])
        self.assertIn("not AI-generated", body["message"])
        self.assertEqual(body["options"]["max_count"], 4)

    def test_generated_passthrough(self):
        fake = {"images": [{"url": "data:image/png;base64,x",
                            "generated": True,
                            "provider": "nvidia-nim", "model": "flux"}],
                "errors": [], "generated": True,
                "provider": "nvidia-nim", "model": "flux",
                "requested_count": 1}
        with mock.patch("rag.web.generate_images",
                        return_value=fake) as gen:
            status, body = self.post(
                {"prompt": "a cat", "style": "anime",
                 "size": "wide", "count": 1, "seed": 7,
                 "mode": "variation"})
        self.assertEqual(status, 200)
        self.assertTrue(body["generated"])
        kwargs = gen.call_args.kwargs
        self.assertEqual(kwargs["style"], "anime")
        self.assertEqual(kwargs["size_id"], "wide")
        self.assertEqual(kwargs["mode"], "variation")
        self.assertEqual(kwargs["seed"], 7)


class UiSnippetTest(unittest.TestCase):
    def test_studio_controls_present(self):
        for marker in ("imgstudio-prompt", "imgstudio-generate",
                       "imgstudio-gallery", "imgstudio-history-grid",
                       "imgstudio-pill", "/api/image-generate",
                       "Create image", "Variation", "Copy prompt",
                       "Retrieved · not AI-generated"):
            self.assertIn(marker, INDEX_HTML)

    def test_no_emoji_in_snippet(self):
        from rag.image_ui import IMAGE_UI_SNIPPET
        for char in IMAGE_UI_SNIPPET:
            self.assertLess(ord(char), 0x1F000,
                            f"emoji-like char {char!r} in snippet")


if __name__ == "__main__":
    unittest.main()
