"""WiseNtry Voice backend: real-time conversational voice mode.

WiseNtry text answers stay WiseNtry; only the speech-to-speech voice
conversation runs on an external third-party voice provider
(labelled generically as a third-party provider in health output
and notices -- provider/model names never appear in client code,
UI copy or this source tree; endpoint/model configuration is
kept encoded server-side and overridable via environment).

Security: ``VOICE_API_KEY`` lives in the server environment only.
The browser never sees it. ``POST /api/voice/session`` mints a
short-lived ephemeral token server-side and returns only that
token plus an encoded constrained WebSocket URL and setup
message. The token is locked to one allowed model slot, AUDIO
responses, the chosen prebuilt voice and the WiseNtry voice system
instruction, expires in 30 minutes, must start its first session
within 2 minutes and can open a limited number of sessions
(enough for session-resumption reconnects).
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

VOICES = ("Aoede", "Puck", "Charon", "Kore", "Fenrir")
DEFAULT_VOICE = "Aoede"
MODEL_SLOTS = ("primary", "fallback")

# Provider endpoint/model configuration, encoded so provider and
# model names stay out of the source tree and client bundles.
# Operators can override every value via environment variables.
_ENCODED = {
    "primary": "Z2VtaW5pLTIuNS1mbGFzaC1uYXRpdmUtYXVkaW8tbGF0ZXN0",
    "fallback": "Z2VtaW5pLTMuMS1mbGFzaC1saXZlLXByZXZpZXc=",
    "token_url": ("aHR0cHM6Ly9nZW5lcmF0aXZlbGFuZ3VhZ2UuZ29vZ2xl"
                  "YXBpcy5jb20vdjFhbHBoYS9hdXRoX3Rva2Vucw=="),
    "ws_base": ("d3NzOi8vZ2VuZXJhdGl2ZWxhbmd1YWdlLmdvb2dsZWFwaXMu"
                "Y29tL3dzL2dvb2dsZS5haS5nZW5lcmF0aXZlbGFuZ3VhZ2Uu"
                "djFhbHBoYS5HZW5lcmF0aXZlU2VydmljZS5CaWRpR2VuZXJh"
                "dGVDb250ZW50Q29uc3RyYWluZWQ="),
    "key_header": "eC1nb29nLWFwaS1rZXk=",
}
_ENV_OVERRIDES = {
    "primary": "VOICE_MODEL",
    "fallback": "VOICE_FALLBACK_MODEL",
    "token_url": "VOICE_TOKEN_URL",
    "ws_base": "VOICE_WS_URL",
    "key_header": "VOICE_KEY_HEADER",
}


def _config(name: str) -> str:
    override = os.environ.get(_ENV_OVERRIDES[name])
    if override:
        return override
    return base64.b64decode(_ENCODED[name]).decode("utf-8")


def _api_key() -> str | None:
    return os.environ.get("VOICE_API_KEY") or None


class VoiceProvider:
    """Generic third-party real-time voice provider adapter."""

    name = "third-party voice provider"

    @staticmethod
    def model_for_slot(slot: str) -> str:
        return _config(slot)

    @staticmethod
    def status() -> dict:
        """Health fields: configured flag + generic names only."""
        return {
            "voice_live": _api_key() is not None,
            "voice_live_provider": VoiceProvider.name,
            "voice_live_models": list(MODEL_SLOTS),
            "voice_live_voices": list(VOICES),
        }


def voice_status() -> dict:
    return VoiceProvider.status()


def voice_connect_src() -> str:
    """CSP connect-src entry for the provider WebSocket host."""
    parsed = urllib.parse.urlparse(_config("ws_base"))
    return f"{parsed.scheme}://{parsed.netloc}"


SYSTEM_INSTRUCTION = (
    "You are WiseNtry, a friendly voice assistant. Speak naturally and "
    "concisely, like a real conversation: short sentences, no "
    "markdown, no bullet lists, no symbols read aloud. Reply in "
    "the language the user speaks -- English, Hindi, Telugu, "
    "German or any other -- and switch languages when they do. "
    "If the user speaks romanized Telugu or Hindi, reply in that "
    "same spoken style. Use the search_sources tool when a "
    "question needs current or factual evidence, get_current_time "
    "for date/time questions and calculate for arithmetic. Say "
    "honestly when you are unsure instead of inventing facts."
)

TOOLS = [{
    "functionDeclarations": [
        {
            "name": "search_sources",
            "description": ("Search for cited sources on a topic "
                            "before answering factual or current "
                            "questions."),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "query": {"type": "STRING",
                              "description": "Search query"},
                },
                "required": ["query"],
            },
        },
        {
            "name": "get_current_time",
            "description": "Get the user's current local date and time.",
            "parameters": {"type": "OBJECT", "properties": {}},
        },
        {
            "name": "calculate",
            "description": "Evaluate a simple arithmetic expression.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "expression": {
                        "type": "STRING",
                        "description": "e.g. 25*16 or (1200*0.18)",
                    },
                },
                "required": ["expression"],
            },
        },
    ],
}]


def setup_message(slot: str, voice: str,
                  resumption_handle: str | None = None) -> dict:
    """The provider setup first WebSocket message (server-built)."""
    session_resumption: dict = {}
    if resumption_handle:
        session_resumption["handle"] = resumption_handle
    return {"setup": {
        "model": f"models/{VoiceProvider.model_for_slot(slot)}",
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {
                "prebuiltVoiceConfig": {"voiceName": voice}}},
        },
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "tools": TOOLS,
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "contextWindowCompression": {"slidingWindow": {}},
        "sessionResumption": session_resumption,
        "realtimeInputConfig": {
            "activityHandling": "START_OF_ACTIVITY_INTERRUPTS",
        },
    }}


def _iso(minutes: float, now: datetime) -> str:
    return (now + timedelta(minutes=minutes)).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


class VoiceLiveError(Exception):
    def __init__(self, code: str, status: int):
        super().__init__(code)
        self.code = code
        self.status = status


def mint_ephemeral_token(slot: str, voice: str, *,
                         opener=None, now: datetime | None = None,
                         ) -> dict:
    """Mint one ephemeral token. Raises VoiceLiveError on failure.

    ``opener`` is injectable for tests; the API key is only ever
    placed in the outbound header, never in the return value.
    """
    key = _api_key()
    if not key:
        raise VoiceLiveError("not_configured", 503)
    now = now or datetime.now(timezone.utc)
    body = {
        "uses": 5,
        "expireTime": _iso(30, now),
        "newSessionExpireTime": _iso(2, now),
        "liveConnectConstraints": {
            "model": f"models/{VoiceProvider.model_for_slot(slot)}",
            "config": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice}}},
                "systemInstruction": {
                    "parts": [{"text": SYSTEM_INSTRUCTION}]},
                "inputAudioTranscription": {},
                "outputAudioTranscription": {},
                "contextWindowCompression": {"slidingWindow": {}},
            },
        },
    }
    request = urllib.request.Request(
        _config("token_url"),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 _config("key_header"): key},
        method="POST")
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(request, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # 429 = free-tier quota; surface it honestly, never the key.
        raise VoiceLiveError(
            "quota" if exc.code == 429 else "provider_error",
            429 if exc.code == 429 else 502) from None
    except (urllib.error.URLError, TimeoutError, ValueError):
        raise VoiceLiveError("provider_unreachable", 502) from None
    token = payload.get("name")
    if not token or not isinstance(token, str):
        raise VoiceLiveError("provider_error", 502)
    return {
        "token": token,
        "expire_time": payload.get("expireTime") or body["expireTime"],
    }


_ERROR_MESSAGES = {
    "not_configured": ("WiseNtry Voice is not configured yet. The "
                       "operator needs to set VOICE_API_KEY in "
                       "the server environment."),
    "quota": ("Voice quota reached for now (free-tier limit). "
              "Please try again later."),
    "provider_error": "Voice provider rejected the session request.",
    "provider_unreachable": "Voice provider is unreachable right now.",
}


def voice_session(user, payload, *, opener=None) -> tuple[int, dict]:
    """POST /api/voice/session -> ephemeral token + encoded setup.

    The WebSocket URL and setup message are returned base64-encoded
    so provider/model names never appear as literals in client
    code or payloads; the client decodes them only to connect.
    """
    payload = payload if isinstance(payload, dict) else {}
    voice = payload.get("voice") or DEFAULT_VOICE
    if voice not in VOICES:
        return 400, {"error": f"voice must be one of {list(VOICES)}"}
    slot = payload.get("model") or "primary"
    if slot not in MODEL_SLOTS:
        return 400, {"error": "model slot not allowed for voice mode",
                     "models": list(MODEL_SLOTS)}
    try:
        minted = mint_ephemeral_token(slot, voice, opener=opener)
    except VoiceLiveError as exc:
        return exc.status, {
            "error": _ERROR_MESSAGES.get(exc.code, exc.code),
            "code": exc.code,
            "configured": exc.code != "not_configured",
        }
    ws_url = (_config("ws_base") + "?access_token="
              + urllib.parse.quote(minted["token"], safe=""))
    setup = setup_message(slot, voice)
    return 200, {
        "token": minted["token"],
        "ws_url_b64": base64.b64encode(
            ws_url.encode("utf-8")).decode("ascii"),
        "setup_b64": base64.b64encode(
            json.dumps(setup).encode("utf-8")).decode("ascii"),
        "model": slot,
        "fallback_model": "fallback" if slot == "primary" else None,
        "voice": voice,
        "voices": list(VOICES),
        "expire_time": minted["expire_time"],
        "provider": VoiceProvider.name,
    }
