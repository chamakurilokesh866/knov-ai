"""Optional indic-chat-lid-small pre-router (third-party, Apache-2.0).

Romanized Indic chat ("meeru ela unnaru") is where the deterministic
detector in rag.languages is weakest.  When WISENTRY_LID_URL points at a
llama-server sidecar serving altslate/indic-chat-lid-small-GGUF Q8_0
(--embedding --pooling mean), this module asks it for an embedding,
runs the small classifier head locally (rag/lid_head.bin, pure
stdlib, no numpy needed) and returns a language + script.

Fallback-safe by design, per workspace/knov-lid-eval/REPORT.md:
explicit user choice and native Indic script never reach the model,
Latin-script input needs >= 2 words, hi-Latn+ur-Latn merge to Hindi,
only confidence >= WISENTRY_LID_MIN_CONF (0.55) for a WiseNtry-supported
code is accepted (si falls back; sd is supported since the
22-language upgrade, its sd/sd-Latn labels already existed), hard
timeout.  The model has NO labels for brx/doi/ks/kok/mai/mni/ne/sat
(checked against LABELS below), so those languages never come from
the model: native script and romanized keyword detection in
rag.languages handle them, and a low-confidence/other result falls
back to that detector unchanged.
WISENTRY_LID_TIMEOUT_MS (250 ms), and ANY error returns the existing
detector's answer.  No sidecar configured = behaviour unchanged.
This is a third-party model, not a WiseNtry model; see
THIRD_PARTY_NOTICES.md.  The container can bundle the sidecar on
localhost (docs/LID_SIDECAR.md); WISENTRY_LID_ENABLED=0 disables it.
"""

from __future__ import annotations

from .envcompat import env_get

import array
import json
import math
import os
import re
import struct
import urllib.request
from dataclasses import dataclass

LABELS = (
    "bn", "gu", "hi", "kn", "ml", "mr", "pa", "sd", "si", "ta",
    "te", "ur", "bn-Latn", "gu-Latn", "hi-Latn", "kn-Latn",
    "ml-Latn", "mr-Latn", "pa-Latn", "sd-Latn", "si-Latn",
    "ta-Latn", "te-Latn", "ur-Latn", "en", "other",
)
# WiseNtry reply languages the model can name.  si detected but no
# WiseNtry reply templates -> fallback.  de/or/as/sa and the other
# eight scheduled languages (brx/doi/ks/kok/mai/mni/ne/sat) have no
# label and stay with the deterministic detector via
# other/low-confidence.  sd gained templates in the 22-language
# upgrade, so its existing labels are now accepted.
SUPPORTED = frozenset(
    {"en", "hi", "te", "ta", "kn", "ml", "mr", "bn", "gu", "pa",
     "ur", "sd"})
_DIM = 384
_NATIVE_INDIC = re.compile(
    "[ऀ-ॿঀ-৿਀-੿઀-૿଀-୿஀-௿ఀ-౿ಀ-೿"
    "ഀ-ൿ؀-ۿ\u1c50-\u1c7f\uabc0-\uabff]")
_WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class LidResult:
    code: str
    script: str | None = None      # "Latn" | "native" | None
    source: str = "fallback"       # explicit|indic-lid|fallback-*
    confidence: float | None = None


def _env_float(name: str, default: float) -> float:
    try:
        return float(env_get(name, "") or default)
    except ValueError:
        return default


def lid_configured() -> bool:
    return bool(env_get("WISENTRY_LID_URL", "").strip())


def lid_status() -> dict:
    """Health disclosure: configured or not, never the URL."""
    return {"indic_lid_configured": lid_configured(),
            "indic_lid_model": "indic-chat-lid-small (third-party)"}


class _Head:
    """Classifier head from lid_head.bin (float32: dense, norm,
    weight, bias).  Pure stdlib; ~15 ms for the 384x384 matvec."""

    def __init__(self, path: str):
        with open(path, "rb") as fh:
            raw = fh.read()
        n = _DIM * _DIM + _DIM + len(LABELS) * _DIM + len(LABELS)
        if len(raw) != 4 * n:
            raise ValueError("bad lid head size")
        vals = array.array("f")
        vals.frombytes(raw)
        if struct.pack("=f", 1.0) != struct.pack("<f", 1.0):
            vals.byteswap()
        d = _DIM * _DIM
        self.dense = vals[:d]
        self.norm = vals[d:d + _DIM]
        w = d + _DIM
        self.weight = vals[w:w + len(LABELS) * _DIM]
        self.bias = vals[w + len(LABELS) * _DIM:]

    def scores(self, emb: list[float]) -> dict[str, float]:
        if len(emb) != _DIM or not all(math.isfinite(v) for v in emb):
            raise ValueError("bad embedding")
        dense, dim = self.dense, _DIM
        x = []
        for i in range(dim):
            row = dense[i * dim:(i + 1) * dim]
            v = sum(a * b for a, b in zip(row, emb))
            x.append(0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))))
        mean = sum(x) / dim
        var = sum((v - mean) ** 2 for v in x) / dim
        scale = 1.0 / math.sqrt(var + 1e-5)
        x = [(v - mean) * scale * n for v, n in zip(x, self.norm)]
        logits = []
        for j in range(len(LABELS)):
            row = self.weight[j * dim:(j + 1) * dim]
            logits.append(
                sum(a * b for a, b in zip(row, x)) + self.bias[j])
        top = max(logits)
        exps = [math.exp(v - top) for v in logits]
        total = sum(exps)
        return {label: e / total for label, e in zip(LABELS, exps)}


_head: _Head | None = None
_head_failed = False


def _get_head() -> _Head:
    global _head, _head_failed
    if _head is None:
        if _head_failed:
            raise RuntimeError("lid head unavailable")
        path = env_get("WISENTRY_LID_HEAD") or os.path.join(
            os.path.dirname(__file__), "lid_head.bin")
        try:
            _head = _Head(path)
        except Exception:
            _head_failed = True
            raise
    return _head


def _model_scores(text: str) -> dict[str, float]:
    url = env_get("WISENTRY_LID_URL", "").strip().rstrip("/")
    timeout = _env_float("WISENTRY_LID_TIMEOUT_MS", 250.0) / 1000.0
    body = json.dumps(
        {"content": text[:500], "embd_normalize": -1}).encode()
    req = urllib.request.Request(
        url + "/embedding", body,
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    entry = data[0] if isinstance(data, list) else data
    raw = entry["embedding"]
    # llama-server returns [[...384 floats...]] for pooled
    # embeddings in recent builds, [...] in others; accept both
    # (the upstream detect.py likewise reshapes flat).
    if raw and isinstance(raw[0], list):
        raw = raw[0]
    emb = [float(v) for v in raw]
    return _get_head().scores(emb)


def _fallback(raw, fallback, source, confidence=None):
    """Deterministic fallback, keeping the script the user typed.

    A Latin-script prompt the detector calls Telugu/Hindi/etc. is
    romanized: script must be "Latn", not None, or local templates
    and prompts switch the reply to native script.
    """
    code = fallback(raw)
    if _NATIVE_INDIC.search(raw or ""):
        script = "native"
    elif code not in ("en", "de") and any(
            "a" <= c.lower() <= "z" for c in (raw or "")):
        # Deterministic romanized detection (incl. the eight
        # scheduled languages the model cannot name) is Latin
        # script by construction: reply romanized, not native.
        script = "Latn"
    else:
        script = None
    return LidResult(code, script, source, confidence)


def route_language(text: str, fallback, explicit: str | None = None,
                   scores_fn=None) -> LidResult:
    """Language + script for ``text``.  Never raises.

    ``fallback`` is the deterministic detector (rag.languages.
    detect_language).  ``scores_fn`` is injectable for tests.
    """
    if explicit and explicit != "auto":
        return LidResult(explicit, None, "explicit", 1.0)
    raw = text or ""
    if len(_WORDS.findall(raw)) < 2 or not any(
            c.isalpha() for c in raw):
        return _fallback(raw, fallback, "fallback-short")
    if _NATIVE_INDIC.search(raw):
        return _fallback(raw, fallback, "fallback-script")
    if scores_fn is None and not lid_configured():
        return _fallback(raw, fallback, "fallback-no-model")
    try:
        scores = dict((scores_fn or _model_scores)(raw))
    except Exception:
        return _fallback(raw, fallback, "fallback-error")
    # Romanized Hindi/Urdu text is often identical: merge, reply hi.
    scores["hi-Latn"] = (scores.get("hi-Latn", 0.0)
                         + scores.get("ur-Latn", 0.0))
    scores.pop("ur-Latn", None)
    if not scores:
        return _fallback(raw, fallback, "fallback-error")
    label, prob = max(scores.items(), key=lambda kv: kv[1])
    code, _, script = label.partition("-")
    if prob < _env_float("WISENTRY_LID_MIN_CONF", 0.55) \
            or code not in SUPPORTED:
        return _fallback(raw, fallback, "fallback-lowconf",
                         round(prob, 3))
    return LidResult(
        code, "Latn" if script or code == "en" else "native",
        "indic-lid", round(prob, 3))
