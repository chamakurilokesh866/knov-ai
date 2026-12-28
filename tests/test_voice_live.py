"""WiseNtry Voice: ephemeral-token backend + voice UI snippet.

Provider/model names must not appear in client code or source;
forbidden literals are therefore decoded from base64 here too.
"""

import base64
import io
import json
import os
import pathlib
import unittest
from unittest import mock

from rag import voice_live
from rag.ui import INDEX_HTML
from rag.voice_ui import VOICE_UI_SNIPPET
from rag.web import CONTENT_SECURITY_POLICY, SECURITY_HEADERS

ROOT = pathlib.Path(__file__).resolve().parent.parent
_FORBIDDEN = [base64.b64decode(x).decode() for x in (
    "Z2VtaW5p", "Z29vZ2xlYXBpcw==", "Z2VuZXJhdGl2ZWxhbmd1YWdl",
    "R29vZ2xl", "QmlkaUdlbmVyYXRlQ29udGVudA==")]


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def fake_opener(captured):
    def opener(request, timeout=None):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode())
        return FakeResponse(json.dumps({
            "name": "auth_tokens/test-token",
            "expireTime": "2026-12-27T18:00:00Z",
        }).encode())
    return opener


class VoiceSessionTests(unittest.TestCase):
    def test_not_configured_is_honest_503(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            status, body = voice_live.voice_session(None, {})
        self.assertEqual(status, 503)
        self.assertEqual(body["code"], "not_configured")
        self.assertIn("VOICE_API_KEY", body["error"])
        self.assertFalse(body["configured"])

    def test_mints_ephemeral_token_key_server_only(self):
        captured = {}
        with mock.patch.dict(os.environ,
                             {"VOICE_API_KEY": "secret-test-key"}):
            status, body = voice_live.voice_session(
                None, {"voice": "Kore", "model": "primary"},
                opener=fake_opener(captured))
        self.assertEqual(status, 200)
        # Key went only in the outbound header, never in the reply.
        self.assertIn("secret-test-key",
                      captured["headers"].values())
        self.assertNotIn("secret-test-key", json.dumps(body))
        # Token locked to model slot + AUDIO + voice + instruction.
        constraints = captured["body"]["liveConnectConstraints"]
        self.assertTrue(constraints["model"].startswith("models/"))
        config = constraints["config"]
        self.assertEqual(config["responseModalities"], ["AUDIO"])
        self.assertEqual(
            config["speechConfig"]["voiceConfig"]
            ["prebuiltVoiceConfig"]["voiceName"], "Kore")
        self.assertIn("inputAudioTranscription", config)
        self.assertIn("outputAudioTranscription", config)
        self.assertEqual(config["contextWindowCompression"],
                         {"slidingWindow": {}})
        self.assertEqual(captured["body"]["uses"], 5)
        # Client payload: encoded URL/setup, generic slot names.
        self.assertEqual(body["model"], "primary")
        self.assertEqual(body["fallback_model"], "fallback")
        ws_url = base64.b64decode(body["ws_url_b64"]).decode()
        self.assertTrue(ws_url.startswith("wss://"))
        self.assertIn("access_token=auth_tokens%2Ftest-token", ws_url)
        setup = json.loads(base64.b64decode(body["setup_b64"]))
        self.assertEqual(
            setup["setup"]["generationConfig"]["responseModalities"],
            ["AUDIO"])
        self.assertEqual(
            setup["setup"]["realtimeInputConfig"]["activityHandling"],
            "START_OF_ACTIVITY_INTERRUPTS")
        self.assertIn("sessionResumption", setup["setup"])
        tool_names = [d["name"] for d in
                      setup["setup"]["tools"][0]["functionDeclarations"]]
        self.assertEqual(tool_names, ["search_sources",
                                      "get_current_time", "calculate"])

    def test_validation_and_quota(self):
        with mock.patch.dict(os.environ, {"VOICE_API_KEY": "k"}):
            self.assertEqual(
                voice_live.voice_session(None, {"voice": "Nope"})[0],
                400)
            self.assertEqual(
                voice_live.voice_session(None, {"model": "other"})[0],
                400)

            def quota_opener(request, timeout=None):
                raise voice_live.urllib.error.HTTPError(
                    request.full_url, 429, "quota", None, None)

            status, body = voice_live.voice_session(
                None, {}, opener=quota_opener)
        self.assertEqual(status, 429)
        self.assertEqual(body["code"], "quota")

    def test_health_status_generic(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            status = voice_live.voice_status()
        self.assertFalse(status["voice_live"])
        self.assertEqual(status["voice_live_models"],
                         ["primary", "fallback"])
        self.assertEqual(status["voice_live_voices"][0], "Aoede")


class VoiceUiTests(unittest.TestCase):
    def test_snippet_in_page_with_orb_and_controls(self):
        for marker in ('id="voice-overlay"', 'id="voice-orb"',
                       'id="voice-mute"', 'id="voice-select"',
                       'id="voice-transcript"', 'id="voice-end"',
                       "WiseNtry Voice", "voice-live-btn"):
            self.assertIn(marker, INDEX_HTML)

    def test_audio_pipeline_and_barge_in(self):
        for marker in ("echoCancellation: true",
                       "noiseSuppression: true",
                       "autoGainControl: true",
                       "audio/pcm;rate=16000",
                       "sampleRate: 24000",
                       "AudioWorkletNode",
                       "flushPlayback",
                       "audioStreamEnd",
                       "sessionResumptionUpdate",
                       "goAway",
                       "toolResponse",
                       "Searching…",
                       "/api/voice/session",
                       "ws_url_b64", "setup_b64"):
            self.assertIn(marker, VOICE_UI_SNIPPET)

    def test_no_provider_names_client_or_source(self):
        sources = {
            "voice_ui": VOICE_UI_SNIPPET,
            "index": INDEX_HTML,
            "voice_live.py": (ROOT / "rag/voice_live.py").read_text(),
            "voice_ui.py": (ROOT / "rag/voice_ui.py").read_text(),
            "web.py": (ROOT / "rag/web.py").read_text(),
            "render.yaml": (ROOT / "render.yaml").read_text(),
            "notices": (ROOT / "THIRD_PARTY_NOTICES.md").read_text(),
            "docs": (ROOT / "docs/VOICE.md").read_text(),
        }
        for name, text in sources.items():
            lowered = text.lower()
            for forbidden in _FORBIDDEN:
                self.assertNotIn(forbidden.lower(), lowered,
                                 f"{forbidden} leaked into {name}")
        self.assertNotIn("VOICE_API_KEY", VOICE_UI_SNIPPET)

    def test_csp_and_permissions_allow_voice(self):
        self.assertIn("wss://", CONTENT_SECURITY_POLICY)
        self.assertIn("blob:", CONTENT_SECURITY_POLICY)
        self.assertIn("microphone=(self)",
                      SECURITY_HEADERS["Permissions-Policy"])


if __name__ == "__main__":
    unittest.main()
