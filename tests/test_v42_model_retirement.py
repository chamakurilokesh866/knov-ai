"""WiseNtry v4.2: NVIDIA model retirement (HTTP 410) handling.

Live health showed last_ai_error_detail http_status 410 for
meta/llama-3.1-8b-instruct: NVIDIA NIM retired that model (410
Gone), and meta/llama-3.3-70b-instruct is also end-of-life.
Default is now nvidia/nemotron-3.5-lightning-30b-a3b, the fallback
chain uses current Nemotron 3 ids, 410 is categorised
model_retired, advances the chain, and the dead model is skipped
for the rest of the process (covers a stale NVIDIA_MODEL left in
the Render dashboard).
"""

import io
import json
import os
import unittest
import urllib.error
from unittest import mock

from rag.answer import (
    NVIDIA_DEFAULT_MODEL, NVIDIA_FALLBACK_MODELS, LLMConfig,
    ai_status, call_ai, env_llm_config, reset_ai_state,
    stream_chat_text,
)

SECRET = "nvapi-secret-key-value"
RETIRED = "meta/llama-3.1-8b-instruct"
NEMOTRON = "nvidia/nemotron-3.5-lightning-30b-a3b"


class FakeResponse:
    def __init__(self, payload):
        self._data = payload if isinstance(payload, bytes) \
            else json.dumps(payload).encode()
        self.headers = {"Content-Type": "text/event-stream"
                        if isinstance(payload, bytes)
                        else "application/json"}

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


def ok_response(text="Answer."):
    return FakeResponse({"choices": [{"message": {"content": text}}]})


class V42Base(unittest.TestCase):
    def setUp(self):
        reset_ai_state()

    def tearDown(self):
        reset_ai_state()


class TestDefaultAndChain(V42Base):
    def test_default_model_is_nemotron_lightning(self):
        self.assertEqual(NVIDIA_DEFAULT_MODEL, NEMOTRON)
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": SECRET},
                             clear=True):
            config = env_llm_config()
            status = ai_status()
        self.assertEqual(config.model, NEMOTRON)
        self.assertIsNone(status["ai_model"])  # v15.14 generic

    def test_fallback_chain_current_models_only(self):
        self.assertEqual(NVIDIA_FALLBACK_MODELS, (
            NEMOTRON,
            "nvidia/nemotron-3-super-120b-a12b",
            "z-ai/glm-5.3",
            "deepseek-ai/deepseek-v4.1-flash",
        ))
        for retired in (RETIRED, "meta/llama-3.3-70b-instruct",
                        "nvidia/llama-3.1-nemotron-70b-instruct"):
            self.assertNotIn(retired, NVIDIA_FALLBACK_MODELS)


class TestRetired410(V42Base):
    def test_410_falls_back_to_nemotron(self):
        seen_models = []

        def fake_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode())
            seen_models.append(payload["model"])
            if payload["model"] == RETIRED:
                raise http_error(410, b'{"error":"model retired"}')
            return ok_response()

        # Stale dashboard env still pointing at the retired id.
        env = {"NVIDIA_API_KEY": SECRET, "NVIDIA_MODEL": RETIRED}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen",
                           fake_urlopen):
            config = env_llm_config()
            text = call_ai(config, [{"role": "user", "content": "hi"}])
            status = ai_status()
        self.assertEqual(text, "Answer.")
        self.assertEqual(seen_models, [RETIRED, NEMOTRON])
        self.assertIsNone(status["ai_model"])  # v15.14 generic
        self.assertIsNone(status["last_ai_error"])

    def test_dead_model_skipped_on_second_call(self):
        seen_models = []

        def fake_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode())
            seen_models.append(payload["model"])
            if payload["model"] == RETIRED:
                raise http_error(410, b'{"error":"gone"}')
            return ok_response()

        config = LLMConfig(
            base_url="https://integrate.api.nvidia.com/v1",
            model=RETIRED, api_key=SECRET)
        with mock.patch("rag.answer.urllib.request.urlopen",
                        fake_urlopen):
            call_ai(config, [{"role": "user", "content": "one"}])
            call_ai(config, [{"role": "user", "content": "two"}])
        # Retired id probed once, then never again this process.
        self.assertEqual(seen_models, [RETIRED, NEMOTRON, NEMOTRON])

    def test_stream_410_falls_back_and_skips_dead(self):
        seen_models = []

        def fake_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode())
            seen_models.append(payload["model"])
            if payload["model"] == RETIRED:
                raise http_error(410, b'{"error":"gone"}')
            sse = (b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
                   b'data: [DONE]\n\n')
            return FakeResponse(sse)

        config = LLMConfig(
            base_url="https://integrate.api.nvidia.com/v1",
            model=RETIRED, api_key=SECRET)
        with mock.patch("rag.answer.urllib.request.urlopen",
                        fake_urlopen):
            first = "".join(stream_chat_text(
                config, [{"role": "user", "content": "hi"}]))
            second = "".join(stream_chat_text(
                config, [{"role": "user", "content": "hi again"}]))
        self.assertEqual((first, second), ("Hi", "Hi"))
        self.assertEqual(seen_models, [RETIRED, NEMOTRON, NEMOTRON])

    def test_all_retired_raises_model_retired_detail(self):
        calls = []

        def fake_urlopen(request, timeout=None):
            calls.append(json.loads(request.data.decode())["model"])
            raise http_error(410, b'{"error":"gone SECRET-BODY"}')

        env = {"NVIDIA_API_KEY": SECRET, "NVIDIA_MODEL": RETIRED}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen",
                           fake_urlopen):
            config = env_llm_config()
            with self.assertRaises(Exception) as ctx:
                call_ai(config, [{"role": "user", "content": "hi"}])
            status = ai_status()
            # Second call: everything known dead, no network at all.
            with self.assertRaises(Exception) as ctx2:
                call_ai(config, [{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.category, "model_retired")
        self.assertEqual(ctx.exception.http_status, 410)
        self.assertEqual(ctx2.exception.category, "model_retired")
        self.assertEqual(calls[:5], [RETIRED, *NVIDIA_FALLBACK_MODELS])  # + cross-provider slot
        self.assertEqual(status["last_ai_error"], "model_retired")
        self.assertEqual(status["last_ai_error_detail"],
                         {"category": "model_retired", "http_status": 410})
        self.assertNotIn(SECRET, json.dumps(status))
        self.assertNotIn("SECRET-BODY", json.dumps(status))


if __name__ == "__main__":
    unittest.main()
