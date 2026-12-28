"""WiseNtry v4.3: Nemotron bad_response / reasoning-only handling.

Live: a Telangana answer showed "AI unavailable (bad response)".
Reasoning models may return empty content with reasoning_content,
content as list parts, inline <think> blocks, or finish_reason
"length" truncated before content. Raw reasoning must never reach
the user; retry once for a direct answer with more tokens.
"""

import json
import os
import unittest
from unittest import mock

from rag.answer import (
    LLMConfig, ai_status, call_ai, reset_ai_state, stream_chat_text,
)

SECRET = "nvapi-secret-key-value"
CONFIG = LLMConfig(
    base_url="https://integrate.api.nvidia.com/v1",
    model="nvidia/nemotron-3.5-lightning-30b-a3b", api_key=SECRET)
MSGS = [{"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "What is Telangana famous for?"}]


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


def completion(message, finish="stop"):
    return FakeResponse({"choices": [
        {"message": message, "finish_reason": finish}]})


class V43Base(unittest.TestCase):
    def setUp(self):
        reset_ai_state()

    def tearDown(self):
        reset_ai_state()


class TestNonStreamShapes(V43Base):
    def test_content_list_parts(self):
        def fake(request, timeout=None):
            return completion({"content": [
                {"type": "text", "text": "Hyderabad, "},
                {"type": "text", "text": "biryani and Charminar."}]})
        with mock.patch("rag.answer.urllib.request.urlopen", fake):
            text = call_ai(CONFIG, MSGS)
        self.assertEqual(text, "Hyderabad, biryani and Charminar.")

    def test_reasoning_only_retries_direct_with_more_tokens(self):
        payloads = []

        def fake(request, timeout=None):
            payload = json.loads(request.data.decode())
            payloads.append(payload)
            if len(payloads) == 1:
                return completion(
                    {"content": "", "reasoning_content": "secret chain"},
                    finish="length")
            return completion({"content": "Direct answer."})

        with mock.patch("rag.answer.urllib.request.urlopen", fake):
            text = call_ai(CONFIG, MSGS)
        self.assertEqual(text, "Direct answer.")
        self.assertNotIn("secret chain", text)
        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[1]["max_tokens"], 4096)
        self.assertIn("Answer directly",
                      payloads[1]["messages"][0]["content"])

    def test_think_block_stripped(self):
        def fake(request, timeout=None):
            return completion(
                {"content": "<think>hidden</think>Visible answer."})
        with mock.patch("rag.answer.urllib.request.urlopen", fake):
            self.assertEqual(call_ai(CONFIG, MSGS), "Visible answer.")

    def test_partial_length_content_used(self):
        calls = []

        def fake(request, timeout=None):
            calls.append(1)
            return completion({"content": "Partial but usable"},
                              finish="length")
        with mock.patch("rag.answer.urllib.request.urlopen", fake):
            self.assertEqual(call_ai(CONFIG, MSGS), "Partial but usable")
        self.assertEqual(len(calls), 1)

    def test_still_empty_is_empty_response_and_falls_back(self):
        models = []

        def fake(request, timeout=None):
            payload = json.loads(request.data.decode())
            models.append(payload["model"])
            if payload["model"] == CONFIG.model:
                return completion(
                    {"content": None, "reasoning_content": "thinking"},
                    finish="length")
            return completion({"content": "Fallback answer."})

        with mock.patch("rag.answer.urllib.request.urlopen", fake):
            text = call_ai(CONFIG, MSGS)
        self.assertEqual(text, "Fallback answer.")
        # First model: standard + direct retry, then next model.
        self.assertEqual(models[:2], [CONFIG.model, CONFIG.model])
        self.assertNotEqual(models[2], CONFIG.model)

    def test_all_empty_category_accurate_no_reasoning_leak(self):
        def fake(request, timeout=None):
            return completion(
                {"content": "", "reasoning_content": "SECRET-REASONING"},
                finish="length")
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": SECRET},
                             clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", fake):
            with self.assertRaises(Exception) as ctx:
                call_ai(CONFIG, MSGS)
            status = ai_status()
        self.assertEqual(ctx.exception.category, "empty_response")
        self.assertEqual(status["last_ai_error"], "empty_response")
        self.assertNotIn("SECRET-REASONING", json.dumps(status))
        self.assertNotIn(SECRET, json.dumps(status))


class TestStreamShapes(V43Base):
    def test_stream_list_part_content(self):
        def fake(request, timeout=None):
            sse = (b'data: {"choices":[{"delta":{"content":'
                   b'[{"type":"text","text":"Hello "}]}}]}\n\n'
                   b'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
                   b'data: [DONE]\n\n')
            return FakeResponse(sse)
        with mock.patch("rag.answer.urllib.request.urlopen", fake):
            self.assertEqual(
                "".join(stream_chat_text(CONFIG, MSGS)), "Hello world")

    def test_stream_reasoning_only_retries_nonstream(self):
        payloads = []

        def fake(request, timeout=None):
            payload = json.loads(request.data.decode())
            payloads.append(payload)
            if payload.get("stream"):
                sse = (b'data: {"choices":[{"delta":'
                       b'{"reasoning_content":"secret chain"},'
                       b'"finish_reason":"length"}]}\n\n'
                       b'data: [DONE]\n\n')
                return FakeResponse(sse)
            return completion({"content": "Stream fallback answer."})

        with mock.patch("rag.answer.urllib.request.urlopen", fake):
            text = "".join(stream_chat_text(CONFIG, MSGS))
        self.assertEqual(text, "Stream fallback answer.")
        self.assertNotIn("secret chain", text)
        self.assertTrue(payloads[0].get("stream"))
        self.assertFalse(payloads[1].get("stream"))

    def test_stream_think_block_not_yielded(self):
        def fake(request, timeout=None):
            sse = (b'data: {"choices":[{"delta":'
                   b'{"content":"<think>hidden"}}]}\n\n'
                   b'data: {"choices":[{"delta":'
                   b'{"content":"still hidden</think>Visible"}}]}\n\n'
                   b'data: [DONE]\n\n')
            return FakeResponse(sse)
        with mock.patch("rag.answer.urllib.request.urlopen", fake):
            self.assertEqual(
                "".join(stream_chat_text(CONFIG, MSGS)), "Visible")

    def test_stream_non_sse_reasoning_only_retries(self):
        payloads = []

        def fake(request, timeout=None):
            payload = json.loads(request.data.decode())
            payloads.append(payload)
            if len(payloads) == 1:
                return completion(
                    {"content": "", "reasoning_content": "thinking"},
                    finish="length")
            return completion({"content": "JSON fallback."})

        with mock.patch("rag.answer.urllib.request.urlopen", fake):
            self.assertEqual(
                "".join(stream_chat_text(CONFIG, MSGS)), "JSON fallback.")


if __name__ == "__main__":
    unittest.main()
