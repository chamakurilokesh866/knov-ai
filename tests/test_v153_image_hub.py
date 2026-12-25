"""v15.3 Image hub: templates, viewer, edit toolbar, pixel backend."""

import base64
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from PIL import Image

from rag.image_edit import ImageEditError, edit_image
from rag.image_ui import IMAGE_UI_SNIPPET
from rag.ui import INDEX_HTML
from rag.web import RagWebApp, make_handler


def data_url(image):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(
        buf.getvalue()).decode()


def decode(result):
    raw = result["image"]["url"].split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(raw)))


def scene(width=200, height=100):
    """White background, red square subject in the middle."""
    image = Image.new("RGB", (width, height), (255, 255, 255))
    for x in range(width // 2 - 20, width // 2 + 20):
        for y in range(height // 2 - 20, height // 2 + 20):
            image.putpixel((x, y), (220, 30, 30))
    return image


class PixelEditTest(unittest.TestCase):
    def test_resize_aspect_centre_crops(self):
        result = edit_image({"operation": "resize_aspect",
                             "image": data_url(scene(200, 100)),
                             "aspect": "1:1"})
        self.assertTrue(result["edited"])
        self.assertFalse(result["generated"])
        self.assertEqual((result["image"]["width"],
                          result["image"]["height"]), (100, 100))
        result = edit_image({"operation": "resize_aspect",
                             "image": data_url(scene(200, 100)),
                             "aspect": "9:16", "max_edge": 160})
        self.assertAlmostEqual(
            result["image"]["width"] / result["image"]["height"],
            9 / 16, places=2)

    def test_resize_aspect_rejects_bad_aspect(self):
        with self.assertRaises(ImageEditError):
            edit_image({"operation": "resize_aspect",
                        "image": data_url(scene()), "aspect": "7:5"})

    def test_erase_fills_region(self):
        result = edit_image({
            "operation": "erase", "image": data_url(scene()),
            "regions": [{"x": 0.4, "y": 0.3, "w": 0.2, "h": 0.4}],
            "fill": "white"})
        out = decode(result).convert("RGB")
        self.assertEqual(out.getpixel((100, 50)), (255, 255, 255))
        self.assertIn("not generatively inpainted", result["note"])

    def test_erase_transparent_and_validation(self):
        result = edit_image({
            "operation": "erase", "image": data_url(scene()),
            "regions": [{"x": 0, "y": 0, "w": 0.5, "h": 0.5}],
            "fill": "transparent"})
        self.assertEqual(decode(result).convert("RGBA")
                         .getpixel((10, 10))[3], 0)
        with self.assertRaises(ImageEditError):
            edit_image({"operation": "erase",
                        "image": data_url(scene()), "regions": []})
        with self.assertRaises(ImageEditError):
            edit_image({"operation": "erase",
                        "image": data_url(scene()),
                        "regions": [{"x": 0, "y": 0, "w": 1, "h": 1}],
                        "fill": "magic"})

    def test_remove_background_plain(self):
        result = edit_image({"operation": "remove_background",
                             "image": data_url(scene())})
        out = decode(result).convert("RGBA")
        self.assertEqual(out.getpixel((2, 2))[3], 0)
        self.assertEqual(out.getpixel((100, 50))[3], 255)
        self.assertIn("not AI segmentation", result["note"])

    def test_remove_background_all_background_rejected(self):
        solid = Image.new("RGB", (40, 40), (10, 20, 30))
        with self.assertRaises(ImageEditError):
            edit_image({"operation": "remove_background",
                        "image": data_url(solid)})

    def test_rotate_and_flip(self):
        result = edit_image({"operation": "rotate",
                             "image": data_url(scene(200, 100)),
                             "angle": 90})
        self.assertEqual((result["image"]["width"],
                          result["image"]["height"]), (100, 200))
        result = edit_image({"operation": "flip",
                             "image": data_url(scene()),
                             "direction": "vertical"})
        self.assertTrue(result["ok"])

    def test_bad_inputs(self):
        for payload in ({"operation": "nope", "image": "x"},
                        {"operation": "flip", "image": "not-base64!!"},
                        {"operation": "flip"},
                        "nope"):
            with self.assertRaises(ImageEditError):
                edit_image(payload)


class EndpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = RagWebApp.from_directories(
            "data/corpus", "data/datasets")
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
            f"http://127.0.0.1:{self.port}/api/image-edit",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST")
        try:
            with urllib.request.urlopen(request, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_edit_endpoint(self):
        status, body = self.post({
            "operation": "remove_background",
            "image": data_url(scene())})
        self.assertEqual(status, 200)
        self.assertTrue(body["edited"])
        self.assertTrue(body["image"]["url"].startswith(
            "data:image/png;base64,"))

    def test_edit_endpoint_validation(self):
        status, body = self.post({"operation": "erase",
                                  "image": data_url(scene()),
                                  "regions": []})
        self.assertEqual(status, 400)
        self.assertIn("region", body["error"])


class HubUiTest(unittest.TestCase):
    def test_hub_viewer_edit_markers(self):
        for marker in ("Templates", "My images", "imghub-templates",
                       "imghub-mine", "imgtpl-grid", "Product photo",
                       "Festival poster", "imgstudio-composer",
                       "imgviewer", "imgviewer-zoom", "imgviewer-count",
                       "imgviewer-download", "imgedit-panel",
                       "imgedit-describe", "imgedit-remove-bg",
                       "imgedit-erase-toggle", "imgedit-erase-apply",
                       "imgedit-aspect-apply", "/api/image-edit",
                       "Remove background", "Resize aspect",
                       "Upload to edit", "not AI segmentation",
                       "original pixels are not sent"):
            self.assertIn(marker, INDEX_HTML)

    def test_zoom_steps_cover_50_to_300(self):
        self.assertIn("[50, 75, 100, 125, 150, 200, 250, 300]",
                      IMAGE_UI_SNIPPET)

    def test_no_emoji_in_snippet(self):
        for char in IMAGE_UI_SNIPPET:
            self.assertLess(ord(char), 0x1F000,
                            f"emoji-like char {char!r} in snippet")


if __name__ == "__main__":
    unittest.main()
