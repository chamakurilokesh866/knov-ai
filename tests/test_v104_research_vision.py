"""v10.4: ResearchMind general-knowledge (no abstain on science)
+ VisionMind fast-first chain / 768 timeout retry. Mocked only."""
import json
import os
import unittest
from unittest import mock

from rag.db import SqliteStore
from rag.imagegen import (
    NVIDIA_MODEL_CHAIN, generate_image, reset_image_slug_state)
from rag.ingest import Chunk
from rag.retrieval import HybridRetriever
from rag.web import RagWebApp

ENV = ["NVIDIA_API_KEY", "PERPLEXITY_API_KEY", "DECIDER_API_KEY",
       "IMAGE_API_KEY", "IMAGE_MODEL", "IMAGE_PROVIDER",
       "WISENTRY_AI_SUGGESTIONS"]


class Base(unittest.TestCase):
    def setUp(self):
        self.saved = {k: os.environ.get(k) for k in ENV}
        for k in ENV:
            os.environ.pop(k, None)
        os.environ["WISENTRY_AI_SUGGESTIONS"] = "0"
        reset_image_slug_state()
        chunks = [Chunk("c1", "geo.md", "Geo", "France",
                        "Paris is the capital of France.", 0, {})]
        self.app = RagWebApp(HybridRetriever(chunks),
                             db_store=SqliteStore(":memory:"))

    def tearDown(self):
        reset_image_slug_state()
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class TestResearchGeneral(Base):
    def test_ocean_tides_no_evidence_ai_answers(self):
        os.environ["NVIDIA_API_KEY"] = "nv-secret"
        seen = {}

        def fake_ai(config, messages, **kw):
            seen["system"] = messages[0]["content"]
            return ("Ocean tides are mainly caused by the Moon's "
                    "gravity pulling on Earth's oceans, creating "
                    "bulges; Earth's rotation moves coasts through "
                    "them, giving roughly two high tides a day.")

        with mock.patch("rag.web.call_ai", fake_ai), \
                mock.patch("rag.web.search_sources", return_value=[]):
            _, body = self.app.ask({
                "question": "Research why ocean tides happen",
                "model": "researchmind-1b", "images": False})
        self.assertFalse(body["abstained"])
        self.assertEqual(body["mode"], "research")
        self.assertIn("Moon", body["answer"])
        self.assertIn("not live web", body["answer"].lower())
        self.assertIn("**What to verify next**", body["answer"])
        self.assertIn("not live web", (body.get("label") or "").lower())
        self.assertEqual(body["citations"], [])
        self.assertIn("Never abstain", seen["system"])

    def test_abstention_text_retried(self):
        os.environ["NVIDIA_API_KEY"] = "nv-secret"
        calls = []

        def fake_ai(config, messages, **kw):
            calls.append(1)
            if len(calls) == 1:
                return "I could not find reliable evidence, so I won't guess."
            return "Tides come from lunar gravity and Earth rotation."

        with mock.patch("rag.web.call_ai", fake_ai):
            _, body = self.app.ask({
                "question": "Research ocean tides",
                "model": "researchmind-1b", "images": False})
        self.assertFalse(body["abstained"])
        self.assertIn("lunar gravity", body["answer"])
        self.assertGreaterEqual(len(calls), 2)


class FakeResp:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode()

    def read(self, _n=-1):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestVisionFast(Base):
    def test_chain_fast_first_low_steps(self):
        self.assertEqual(NVIDIA_MODEL_CHAIN[0],
                         "black-forest-labs/flux.2-klein-4b")
        self.assertLess(
            NVIDIA_MODEL_CHAIN.index(
                "black-forest-labs/flux.1-schnell"),
            NVIDIA_MODEL_CHAIN.index(
                "black-forest-labs/flux-3-image-klein"))

    def test_timeout_retry_once_768(self):
        os.environ["NVIDIA_API_KEY"] = "nv-secret"
        payloads = []

        def fake(request, timeout=None):
            payloads.append(json.loads(request.data.decode()))
            if len(payloads) == 1:
                raise TimeoutError("timed out")
            return FakeResp({"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen", fake):
            result = generate_image("a cat in Berlin")
        self.assertTrue(result["generated"])
        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[0]["width"], 1024)
        self.assertEqual(payloads[0]["steps"], 4)
        self.assertEqual(payloads[1]["width"], 768)
        self.assertEqual(payloads[1]["height"], 768)
        self.assertEqual(result["size"], 768)

    def test_second_timeout_raises(self):
        os.environ["NVIDIA_API_KEY"] = "nv-secret"
        calls = []

        def fake(request, timeout=None):
            calls.append(1)
            raise TimeoutError("timed out")

        with mock.patch("rag.imagegen.urllib.request.urlopen", fake):
            with self.assertRaises(Exception) as ctx:
                generate_image("a cat")
        self.assertEqual(ctx.exception.category, "timeout")
        self.assertEqual(len(calls), 2)
