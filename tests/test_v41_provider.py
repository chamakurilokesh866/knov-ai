"""WiseNtry v4.1: NVIDIA provider payload/URL fixes + diagnostics.

Live v4 showed last_ai_error="provider_error" with a valid model id.
Root-cause candidates fixed here: base URL without /v1 produced a
wrong path, payload lacked max_tokens/stream, no Accept/User-Agent
headers, provider_error never tried fallback models, and diagnostics
carried no HTTP status.
"""

import io
import json
import os
import unittest
import urllib.error
from unittest import mock

from rag.answer import (
    LLMConfig, _chat_payload, _chat_url, _normalise_base_url,
    ai_status, call_ai, env_llm_config, reset_ai_state, stream_chat_text,
)
from rag.web import RagWebApp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECRET = "nvapi-secret-key-value"
QUESTION = "How many hours per week can a Werkstudent work?"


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


def ok_response(text="20 hours per week [1]."):
    return FakeResponse({"choices": [{"message": {"content": text}}]})


class V41Base(unittest.TestCase):
    def setUp(self):
        reset_ai_state()
        self.app = full_app()

    def tearDown(self):
        reset_ai_state()


class TestBaseUrlVariants(unittest.TestCase):
    def test_nvidia_variants_all_resolve_to_v1_chat(self):
        variants = [
            "https://integrate.api.nvidia.com",
            "https://integrate.api.nvidia.com/",
            "https://integrate.api.nvidia.com/v1",
            "https://integrate.api.nvidia.com/v1/",
            "https://integrate.api.nvidia.com/v1/chat/completions",
            "https://integrate.api.nvidia.com/v1/chat/completions/",
            "https://integrate.api.nvidia.com/v1/v1",
            "https://integrate.api.nvidia.com/chat/completions",
        ]
        for variant in variants:
            config = LLMConfig(base_url=variant, model="m", api_key="k")
            self.assertEqual(
                _chat_url(config),
                "https://integrate.api.nvidia.com/v1/chat/completions",
                variant,
            )

    def test_env_base_url_without_v1_normalised(self):
        env = {"NVIDIA_API_KEY": "k",
               "NVIDIA_BASE_URL": "https://integrate.api.nvidia.com"}
        with mock.patch.dict(os.environ, env, clear=True):
            config = env_llm_config()
        self.assertEqual(config.base_url,
                         "https://integrate.api.nvidia.com/v1")

    def test_non_nvidia_base_unchanged(self):
        self.assertEqual(
            _normalise_base_url("https://api.openai.com/v1/"),
            "https://api.openai.com/v1",
        )
        self.assertEqual(
            _normalise_base_url("http://localhost:11434/v1"),
            "http://localhost:11434/v1",
        )


class TestPayloadAndHeaders(V41Base):
    def test_minimal_openai_payload_and_headers(self):
        seen = {}

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["headers"] = dict(request.header_items())
            seen["payload"] = json.loads(request.data.decode())
            return ok_response()

        env = {"NVIDIA_API_KEY": SECRET,
               "NVIDIA_BASE_URL": "https://integrate.api.nvidia.com"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", fake_urlopen):
            _, body = self.app.ask({"question": QUESTION, "images": False})
        self.assertEqual(body["mode"], "ai")
        self.assertEqual(
            seen["url"],
            "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(
            set(seen["payload"]),
            {"model", "messages", "temperature", "max_tokens", "stream"})
        self.assertIs(seen["payload"]["stream"], False)
        self.assertEqual(seen["payload"]["model"],
                         "nvidia/nemotron-3.5-lightning-30b-a3b")
        headers = {k.lower(): v for k, v in seen["headers"].items()}
        self.assertEqual(headers["accept"], "application/json")
        self.assertEqual(headers["user-agent"], "WiseNtry-AI/4.1")
        self.assertEqual(headers["content-type"], "application/json")
        self.assertNotIn(SECRET, json.dumps(body))

    def test_chat_payload_shapes(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertEqual(
            _chat_payload("m", msgs, stream=True),
            {"model": "m", "messages": msgs, "temperature": 0.2,
             "max_tokens": 1024, "stream": True})
        self.assertEqual(
            _chat_payload("m", msgs, stream=False, minimal=True),
            {"model": "m", "messages": msgs})
        self.assertEqual(
            _chat_payload("m", msgs, stream=True, minimal=True),
            {"model": "m", "messages": msgs, "stream": True})


class TestRetryAndFallback(V41Base):
    def test_400_then_success_with_minimal_payload(self):
        payloads = []

        def fake_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode())
            payloads.append(payload)
            if "temperature" in payload:
                raise http_error(
                    400, b'{"error":"unsupported parameter temperature"}')
            return ok_response()

        env = {"NVIDIA_API_KEY": SECRET}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", fake_urlopen):
            _, body = self.app.ask({"question": QUESTION, "images": False})
            status = ai_status()
        self.assertEqual(body["mode"], "ai")
        self.assertEqual(len(payloads), 2)
        self.assertEqual(set(payloads[1]), {"model", "messages"})
        self.assertEqual(payloads[0]["model"], payloads[1]["model"])
        self.assertIsNone(status["last_ai_error"])
        self.assertIsNone(status["last_ai_error_detail"])

    def test_500_then_fallback_model_success(self):
        seen_models = []

        def fake_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode())
            seen_models.append(payload["model"])
            if payload["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b":
                raise http_error(500, b'{"error":"internal"}')
            return ok_response()

        env = {"NVIDIA_API_KEY": SECRET}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", fake_urlopen):
            _, body = self.app.ask({"question": QUESTION, "images": False})
            status = ai_status()
        self.assertEqual(body["mode"], "ai")
        self.assertEqual(seen_models,
                         ["nvidia/nemotron-3.5-lightning-30b-a3b",
                          "nvidia/nemotron-3-super-120b-a12b"])
        # v15.14: health/status never names a third-party model.
        self.assertIsNone(status["ai_model"])
        self.assertEqual(status["ai_provider"], "third-party")
        self.assertIsNone(status["last_ai_error_detail"])

    def test_stream_500_then_fallback_model_success(self):
        seen_models = []

        def fake_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode())
            seen_models.append(payload["model"])
            if payload["model"] == "meta/llama-3.1-8b-instruct":
                raise http_error(503, b'{"error":"unavailable"}')
            sse = (b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                   b'data: [DONE]\n\n')
            return FakeResponse(sse, "text/event-stream")

        config = LLMConfig(
            base_url="https://integrate.api.nvidia.com",  # no /v1
            model="meta/llama-3.1-8b-instruct", api_key=SECRET)
        with mock.patch("rag.answer.urllib.request.urlopen", fake_urlopen):
            text = "".join(stream_chat_text(
                config, [{"role": "user", "content": "hi"}]))
        self.assertEqual(text, "Hello")
        self.assertEqual(seen_models,
                         ["meta/llama-3.1-8b-instruct",
                          "nvidia/nemotron-3.5-lightning-30b-a3b"])

    def test_auth_still_stops_immediately(self):
        calls = []

        def fake_urlopen(request, timeout=None):
            calls.append(1)
            raise http_error(401, b'{"error":"bad key"}')

        config = LLMConfig(
            base_url="https://integrate.api.nvidia.com/v1",
            model="meta/llama-3.1-8b-instruct", api_key=SECRET)
        with mock.patch("rag.answer.urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(Exception) as ctx:
                call_ai(config, [{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.category, "auth")
        self.assertEqual(ctx.exception.http_status, 401)
        self.assertEqual(len(calls), 1)


class TestDiagnosticsDetail(V41Base):
    def test_health_and_answer_detail_fields_no_key_leak(self):
        def fake_urlopen(request, timeout=None):
            raise http_error(500, b'{"error":"internal SECRET-BODY"}')

        env = {"NVIDIA_API_KEY": SECRET}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", fake_urlopen):
            _, body = self.app.ask({"question": QUESTION, "images": False})
            health = self.app.health()
        # All fallback models tried on provider_error, then
        # honest extractive fallback with safe detail.
        self.assertEqual(body["mode"], "extractive")
        self.assertEqual(body["ai_error"], "provider_error")
        self.assertEqual(body["ai_error_detail"],
                         {"category": "provider_error", "http_status": 500})
        features = health["features"]
        self.assertEqual(features["last_ai_error"], "provider_error")
        self.assertEqual(
            features["last_ai_error_detail"],
            {"category": "provider_error", "http_status": 500})
        for blob in (json.dumps(body), json.dumps(health)):
            self.assertNotIn(SECRET, blob)
            self.assertNotIn("SECRET-BODY", blob)

    def test_health_detail_none_when_not_configured(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            features = self.app.health()["features"]
        self.assertIsNone(features["last_ai_error"])
        self.assertIsNone(features["last_ai_error_detail"])


if __name__ == "__main__":
    unittest.main()
