"""Knov v8: hidden backend, smart suggestions, VS Code code
blocks, ResearchMind-1B, Perplexity Decider Decision Engine.
All provider calls are mocked; no keys are real.
"""

import json
import os
import unittest
import urllib.error
from unittest import mock

from rag.answer import reset_ai_state
from rag.db import SqliteStore
from rag.decider import (
    DECIDER_ENDPOINT,
    decide,
    decider_enabled,
    decider_status,
    normalise_decisions,
    reset_decider_state,
    routing_question,
)
from rag.features import smart_suggestions
from rag.ingest import Chunk
from rag.research import call_perplexity, research_status
from rag.retrieval import HybridRetriever
from rag.router import classify, resolve_agent
from rag.ui import INDEX_HTML
from rag.web import RagWebApp, validate_model

ENV_KEYS = [
    "NVIDIA_API_KEY", "PERPLEXITY_API_KEY", "PERPLEXITY_MODEL",
    "DECIDER_API_KEY", "DECIDER_MODEL", "DECIDER_ENABLED",
    "DECIDER_BASE_URL", "IMAGE_API_KEY", "IMAGE_PROVIDER",
    "IMAGE_MODEL", "IMAGE_BASE_URL", "KNOV_AI_SUGGESTIONS",
]


class FakeResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode()
        self.headers = {"Content-Type": "application/json"}

    def read(self, _n=-1):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_app():
    chunks = [
        Chunk("c1", "world-geography.md", "Geography", "France",
              "Paris is the capital of France. The Eiffel Tower "
              "was completed in 1889.", 0, {}),
        Chunk("c2", "secret-dataset.csv", "Rows", "Row 1",
              "Berlin is the capital of Germany.", 0,
              {"kind": "dataset", "dataset": "secret", "row_id": 1}),
    ]
    return RagWebApp(HybridRetriever(chunks),
                     db_store=SqliteStore(":memory:"))


class V8Base(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        reset_ai_state()
        reset_decider_state()
        self.app = make_app()

    def tearDown(self):
        reset_ai_state()
        reset_decider_state()
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class TestHiddenBackend(V8Base):
    def test_sources_and_stats_user_only(self):
        payload = self.app.sources()
        self.assertEqual(payload["sources"], [])
        self.assertEqual(payload["library"], [])
        status, stats = self.app.stats(None)
        self.assertEqual(status, 200)
        for key in ("sources", "chunks"):
            self.assertNotIn(key, stats)
        self.assertIn("chats", stats)
        self.assertIn("documents", stats)

    def test_ask_hides_backend_names(self):
        status, body = self.app.ask({
            "question": "What is the capital of France?",
            "images": False})
        self.assertEqual(status, 200)
        blob = json.dumps(body)
        self.assertNotIn("world-geography.md", blob)
        self.assertNotIn("secret-dataset", blob)
        self.assertEqual(body["sources_used"], ["Sources checked"])
        self.assertTrue(body["citations"])
        self.assertEqual(body["citations"][0]["source"],
                         "Source checked")
        self.assertEqual(body["chunks"], [])
        self.assertEqual(body["route"]["sources"], [])
        self.assertEqual(len(body["suggestions"]), 4)
        self.assertIsNotNone(body["decision_confidence"])
        self.assertNotIn("probabilities", blob)

    def test_ui_library_no_backend_inventory(self):
        self.assertIn("Your Library", INDEX_HTML)
        self.assertIn("Library", INDEX_HTML)
        for banned in ("Knowledge Base", "Built-in sources",
                       "world-geography", "german_work_vocab"):
            self.assertNotIn(banned, INDEX_HTML)
        self.assertIn("sources_used", INDEX_HTML)
        self.assertIn("Routing confidence", INDEX_HTML)


class TestSuggestions(V8Base):
    def test_template_intents_en_de(self):
        for intent in ("coding", "research", "image_generate",
                       "greeting", "conversation", "document"):
            out = smart_suggestions("Berlin jobs", "answer",
                                    intent=intent)
            self.assertEqual(len(out), 4, intent)
            self.assertTrue(all(out))
        de = smart_suggestions("Berlin", "", intent="research",
                               language="de")
        self.assertTrue(any("Vergleiche" in s for s in de))

    def test_suggestions_after_abstain(self):
        _, body = self.app.ask({
            "question": "What are tomorrow's winning lottery numbers?",
            "images": False})
        self.assertTrue(body["abstained"])
        self.assertEqual(len(body["suggestions"]), 4)


class TestCodeUi(V8Base):
    def test_vscode_code_block_markers(self):
        for marker in (
                "code-tab", "code-lines", "code-scroll",
                "Download", "Wrap", "Run", "tok-kw", "tok-str",
                "tok-num", "tok-com", "tok-fn", "tok-type",
                "code-diff-add", "code-diff-del", '"sandbox", "allow-scripts"',
                "Python runs on your machine"):
            self.assertIn(marker, INDEX_HTML, marker)
        self.assertNotIn("allow-same-origin", INDEX_HTML)


class TestResearchMind(V8Base):
    def test_classify_and_resolve(self):
        route = classify("Latest research on AI jobs, compare options")
        self.assertEqual(route.intent, "research")
        self.assertEqual(resolve_agent("auto", "research"),
                         ("ResearchMind-1B", True))
        self.assertEqual(validate_model({"model": "researchmind-1b"}),
                         ("researchmind-1b", None))

    def test_retrieval_only_fallback_honest(self):
        _, body = self.app.ask({
            "question": "Research the capital of France and compare "
                        "it with Berlin",
            "model": "auto", "images": False})
        self.assertEqual(body["active_agent"], "ResearchMind-1B")
        self.assertEqual(body["mode"], "research")
        self.assertIn("**Answer**", body["answer"])
        self.assertIn("**Evidence**", body["answer"])
        self.assertEqual(len(body["suggestions"]), 4)
        health = self.app.health()["features"]
        self.assertIn("ResearchMind-1B", health["agents"])
        self.assertFalse(health["perplexity_via_nvidia"])
        self.assertTrue(health["backend_sources_hidden"])

    def test_perplexity_exact_call_and_citations(self):
        os.environ["PERPLEXITY_API_KEY"] = "pplx-secret"
        seen = {}

        def fake(request, timeout=None):
            seen["url"] = request.full_url
            seen["auth"] = request.get_header("Authorization")
            seen["payload"] = json.loads(request.data.decode())
            return FakeResponse({
                "choices": [{"message": {"content":
                    "**Answer**\nParis [1].\n\n**Evidence**\n[1]"}}],
                "citations": ["https://example.com/paris"],
                "search_results": [{"url": "https://example.org/x",
                                    "title": "Example X"}],
            })

        with mock.patch("rag.research.urllib.request.urlopen", fake):
            result = call_perplexity("capital of France?")
        self.assertEqual(seen["url"],
                         "https://api.perplexity.ai/chat/completions")
        self.assertEqual(seen["auth"], "Bearer pplx-secret")
        self.assertEqual(seen["payload"]["model"], "sonar")
        self.assertTrue(seen["payload"]["return_citations"])
        self.assertEqual(len(result["citations"]), 2)
        self.assertNotIn("pplx-secret", json.dumps(result))
        status = research_status()
        self.assertEqual(status["researchmind_engine"],
                         "perplexity:sonar")
        self.assertFalse(status["perplexity_via_nvidia"])

    def test_perplexity_failure_falls_back(self):
        os.environ["PERPLEXITY_API_KEY"] = "pplx-secret"

        def fake(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, 500, "err", {}, None)

        with mock.patch("rag.research.urllib.request.urlopen", fake):
            _, body = self.app.ask({
                "question": "Research the capital of France, "
                            "compare with Berlin",
                "model": "researchmind-1b", "images": False})
        self.assertEqual(body["mode"], "research")
        self.assertIn("Paris", body["answer"])
        self.assertNotIn("pplx-secret", json.dumps(body))


class TestDecider(V8Base):
    def test_gate_and_key_source(self):
        os.environ["NVIDIA_API_KEY"] = "nv-secret"
        self.assertFalse(decider_enabled())  # shared key alone: off
        self.assertEqual(decider_status()["decision_engine"],
                         "local-router")
        os.environ["DECIDER_API_KEY"] = "dec-secret"
        self.assertTrue(decider_enabled())
        status = decider_status()
        self.assertEqual(status["decider_key_source"],
                         "DECIDER_API_KEY")
        self.assertNotIn("dec-secret", json.dumps(status))
        os.environ["DECIDER_ENABLED"] = "0"
        self.assertFalse(decider_enabled())

    def test_exact_api_payload_and_parse(self):
        os.environ["DECIDER_API_KEY"] = "dec-secret"
        os.environ["NVIDIA_API_KEY"] = "nv-secret"
        seen = {}

        def fake(request, timeout=None):
            seen["url"] = request.full_url
            seen["auth"] = request.get_header("Authorization")
            seen["payload"] = json.loads(request.data.decode())
            return FakeResponse({"answers": {
                "agent_route": {
                    "choice": "researchmind-1b",
                    "probabilities": {"researchmind-1b": 0.8,
                                      "knov-1b": 0.2},
                    "confidence": 0.8},
                "should_abstain": {
                    "probabilities": {"true": 0.82, "false": 0.18}},
                "truth_score": {"score": 88, "confidence": 0.9},
            }})

        questions = [routing_question(),
                     {"id": "should_abstain", "type": "noul",
                      "instructions": "Abstain?",
                      "criteria": {"true": "insufficient",
                                   "false": "supported"}},
                     {"id": "truth_score", "type": "score",
                      "min": 0, "max": 100,
                      "instructions": "Score reliability",
                      "criteria": {"0": "unsupported",
                                   "100": "grounded"}}]
        with mock.patch("rag.decider.urllib.request.urlopen", fake):
            result = decide("state text", questions)
        self.assertEqual(seen["url"], DECIDER_ENDPOINT)
        self.assertEqual(
            seen["url"],
            "https://integrate.api.nvidia.com/v1/decisions")
        self.assertEqual(seen["auth"], "Bearer dec-secret")
        self.assertEqual(seen["payload"]["model"],
                         "perplexity-ai/pplx-decider-v1.3")
        self.assertEqual(seen["payload"]["state"], "state text")
        q = seen["payload"]["questions"]
        self.assertEqual(q["agent_route"]["type"], "choice")
        self.assertIn("researchmind-1b",
                      q["agent_route"]["criteria"])
        self.assertEqual(q["should_abstain"]["type"], "noul")
        self.assertEqual(set(q["should_abstain"]["criteria"]),
                         {"true", "false"})
        self.assertEqual(q["truth_score"]["type"], "score")
        answers = result["answers"]
        self.assertEqual(answers["agent_route"]["choice"],
                         "researchmind-1b")
        self.assertEqual(answers["should_abstain"]["noul"], "yes")
        self.assertEqual(answers["truth_score"]["score"], 88.0)

    def test_model_override_and_slug_fallback(self):
        os.environ["DECIDER_API_KEY"] = "dec-secret"
        urls = []

        def fake(request, timeout=None):
            payload = json.loads(request.data.decode())
            urls.append(payload["model"])
            if payload["model"] == "perplexity-ai/pplx-decider-v1.3":
                raise urllib.error.HTTPError(
                    request.full_url, 404, "err", {}, None)
            return FakeResponse({"answers": {
                "agent_route": {"choice": "knov-1b",
                                "confidence": 0.7}}})

        with mock.patch("rag.decider.urllib.request.urlopen", fake):
            result = decide("s", [routing_question()])
        self.assertEqual(urls[1], "perplexity/decider-v1.3")
        self.assertEqual(result["model"], "perplexity/decider-v1.3")

        reset_decider_state()
        os.environ["DECIDER_MODEL"] = "custom/decider-x"
        urls.clear()

        def fake2(request, timeout=None):
            urls.append(json.loads(request.data.decode())["model"])
            return FakeResponse({"answers": {
                "agent_route": {"choice": "codemind-1b",
                                "confidence": 0.9}}})

        with mock.patch("rag.decider.urllib.request.urlopen", fake2):
            decide("s", [routing_question()])
        self.assertEqual(urls, ["custom/decider-x"])

    def test_normalise_variants(self):
        out = normalise_decisions(
            {"decisions": [{"id": "truth_score", "score": 140}]},
            [{"id": "truth_score", "type": "score",
              "min": 0, "max": 100}])
        self.assertEqual(out["truth_score"]["score"], 100.0)

    def test_ask_decider_abstention_no_probabilities(self):
        os.environ["DECIDER_API_KEY"] = "dec-secret"
        calls = []

        def fake(request, timeout=None):
            calls.append(request.full_url)
            payload = json.loads(request.data.decode())
            if "should_abstain" in payload["questions"]:
                return FakeResponse({"answers": {
                    "should_abstain": {"noul": "no",
                                       "confidence": 0.9}}})
            return FakeResponse({"answers": {
                "agent_route": {"choice": "knov-1b",
                                "confidence": 0.8}}})

        with mock.patch("rag.decider.urllib.request.urlopen", fake):
            _, body = self.app.ask({
                "question": "What is the capital of France?",
                "model": "auto", "images": False})
        self.assertTrue(calls)
        self.assertIn("Decider abstention check",
                      body["truth_score"]["method"])
        self.assertIsNone(body["truth_score"]["score"])
        self.assertAlmostEqual(body["decision_confidence"], 0.9)
        self.assertFalse(body["abstain_recommended"])
        blob = json.dumps(body)
        self.assertNotIn("probabilities", blob)
        self.assertNotIn("dec-secret", blob)
        health = self.app.health()["features"]
        self.assertTrue(health["decider_enabled"])
        self.assertEqual(health["decider_key_source"],
                         "DECIDER_API_KEY")

    def test_decider_failure_local_fallback(self):
        os.environ["DECIDER_API_KEY"] = "dec-secret"

        def fake(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, 500, "err", {}, None)

        with mock.patch("rag.decider.urllib.request.urlopen", fake):
            _, body = self.app.ask({
                "question": "What is the capital of France?",
                "model": "auto", "images": False})
        self.assertIn("Paris", body["answer"])
        self.assertIsNotNone(body["decision_confidence"])


if __name__ == "__main__":
    unittest.main()
