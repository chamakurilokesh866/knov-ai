"""Tests for world corpus, image retrieval, streaming and history."""

import json
import unittest
from pathlib import Path
from unittest import mock

from rag.images import search_commons, search_images, search_openverse, wants_images
from rag.ingest import ingest_many
from rag.retrieval import HybridRetriever
from rag.web import RagWebApp

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
DATASETS = ROOT / "data" / "datasets"


def full_app() -> RagWebApp:
    return RagWebApp(
        HybridRetriever(ingest_many([(CORPUS, "corpus"), (DATASETS, "dataset")]))
    )


class FakeJsonResponse:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode()

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


COMMONS_PAYLOAD = {
    "query": {"pages": {
        "1": {
            "title": "File:Brandenburg Gate Berlin.jpg",
            "index": 1,
            "imageinfo": [{
                "thumburl": "https://upload.wikimedia.org/thumb/gate.jpg",
                "url": "https://upload.wikimedia.org/gate.jpg",
                "descriptionurl": "https://commons.wikimedia.org/wiki/File:Gate.jpg",
                "extmetadata": {
                    "LicenseShortName": {"value": "CC BY-SA 4.0"},
                    "Artist": {"value": "<a href='#'>Jane Photographer</a>"},
                },
            }],
        }
    }}
}

OPENVERSE_PAYLOAD = {
    "results": [{
        "title": "Berlin skyline",
        "thumbnail": "https://api.openverse.org/thumb/berlin.jpg",
        "url": "https://live.staticflickr.com/berlin.jpg",
        "foreign_landing_url": "https://flickr.com/photos/berlin",
        "license": "by",
        "license_version": "2.0",
        "creator": "Max Mustermann",
    }]
}


class TestWorldCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = full_app()

    def test_no_product_docs_in_default_corpus(self):
        # v8: user-facing sources = Library (empty here); check the
        # internal retriever corpus for product/world docs instead.
        self.assertEqual(self.app.sources()["sources"], [])
        internal = {c.source for c in self.app.retriever.chunks}
        for product in ("roledost.md", "iq-earners.md", "helloooo.md"):
            self.assertNotIn(product, internal)
        for world in ("world-geography.md", "science-and-space.md",
                      "berlin-and-germany-life.md", "languages-of-the-world.md"):
            self.assertIn(world, internal)

    def test_world_question_answered_with_citation(self):
        status, body = self.app.ask({
            "question": "What is the capital of France and when was the Eiffel Tower built?",
            "images": False,
        })
        self.assertEqual(status, 200)
        self.assertFalse(body["abstained"])
        self.assertIn("Paris", body["answer"])
        self.assertTrue(
            any(c["source"] == "Source checked" or c.get("url") for c in body["citations"])
        )


class TestImageRetrieval(unittest.TestCase):
    def test_wants_images_heuristic(self):
        self.assertTrue(wants_images("Show me pictures of Berlin"))
        self.assertTrue(wants_images("What does the Eiffel Tower look like?"))
        # Detailed answers auto-illustrate concrete topics; relevance
        # filter gates what is shown.
        self.assertTrue(wants_images("How many hours can a Werkstudent work?"))

    def test_commons_parsing_with_attribution(self):
        with mock.patch(
            "rag.images.urllib.request.urlopen",
            lambda request, timeout=None: FakeJsonResponse(COMMONS_PAYLOAD),
        ):
            results = search_commons("Brandenburg Gate Berlin")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["provider"], "Wikimedia Commons")
        self.assertEqual(results[0]["license"], "CC BY-SA 4.0")
        self.assertEqual(results[0]["attribution"], "Jane Photographer")
        self.assertIn("commons.wikimedia.org", results[0]["source_page"])

    def test_openverse_parsing_with_attribution(self):
        with mock.patch(
            "rag.images.urllib.request.urlopen",
            lambda request, timeout=None: FakeJsonResponse(OPENVERSE_PAYLOAD),
        ):
            results = search_openverse("Berlin skyline")
        self.assertEqual(results[0]["provider"], "Openverse")
        self.assertEqual(results[0]["license"], "CC BY 2.0")
        self.assertEqual(results[0]["attribution"], "Max Mustermann")

    def test_image_failure_never_raises(self):
        def boom(request, timeout=None):
            raise OSError("offline")

        with mock.patch("rag.images.urllib.request.urlopen", boom):
            self.assertEqual(search_images("Berlin"), [])

    def test_ask_includes_images_when_requested(self):
        app = full_app()
        fake = [{
            "title": "Brandenburg Gate", "thumbnail": "https://x/thumb.jpg",
            "image": "https://x/full.jpg", "source_page": "https://x/page",
            "license": "CC BY-SA 4.0", "attribution": "Jane",
            "provider": "Wikimedia Commons",
        }]
        with mock.patch("rag.web.search_images", return_value=fake):
            status, body = app.ask({
                "question": "Show me pictures of Berlin",
                "images": True,
            })
        self.assertEqual(status, 200)
        self.assertEqual(body["images"], fake)


class TestStreamingAndHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = full_app()

    def test_stream_extractive_deltas_then_done(self):
        events = list(self.app.ask_stream({
            "question": "What is the capital of France?",
            "images": False,
        }))
        kinds = [e["event"] for e in events]
        self.assertEqual(kinds[0], "meta")
        self.assertIn("delta", kinds)
        self.assertEqual(kinds[-1], "done")
        done = events[-1]["data"]
        self.assertIn("Paris", done["answer"])
        streamed = "".join(
            e["data"]["text"] for e in events if e["event"] == "delta"
        )
        self.assertIn("Paris", streamed)

    def test_stream_abstains_out_of_corpus(self):
        events = list(self.app.ask_stream({
            "question": "What are tomorrow's winning lottery numbers?",
            "images": False,
        }))
        done = events[-1]["data"]
        self.assertTrue(done["abstained"])

    def test_followup_uses_history_for_retrieval(self):
        status, body = self.app.ask({
            "question": "And how many hours in the semester breaks?",
            "images": False,
            "history": [
                {"role": "user",
                 "content": "How many hours per week can a Werkstudent work during the semester?"},
                {"role": "assistant", "content": "20 hours per week [1]."},
            ],
        })
        self.assertEqual(status, 200)
        self.assertFalse(body["abstained"])
        self.assertTrue(body["citations"])

    def test_history_validation(self):
        status, body = self.app.ask({
            "question": "Hello?",
            "history": [{"role": "user", "content": "x"}] * 13,
        })
        self.assertEqual(status, 400)

    def test_response_cache_repeated_question(self):
        payload = {"question": "What is gravity?", "images": False}
        first = self.app.ask(payload)
        second = self.app.ask(payload)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
