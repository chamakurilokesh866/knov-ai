"""WiseNtry Decision Engine — Perplexity Decider V1.3 on NVIDIA (v8).

The operator has Perplexity Decider V1.3 available through NVIDIA
(multimodal classification on a Qwen3.8-27B base, structured
decisions/probabilities for choice / noul / score questions, hosted
Preview API with text state).  This module calls it with the existing
server-side ``DECIDER_API_KEY`` (falling back to
``NVIDIA_API_KEY`` when the separate Decider key is absent) and
uses it for:

- agent routing (WiseNtry / CodeMind / VisionMind / ResearchMind
  probabilities),
- Truth Score scoring,
- answer-vs-abstain decisions.

Exact NVIDIA Decisions API (operator-supplied):
``POST https://integrate.api.nvidia.com/v1/decisions`` with
``Authorization: Bearer $DECIDER_API_KEY`` and body
``{"model": "perplexity-ai/pplx-decider-v1.3", "state": "...",
"questions": {"safe_to_run": {"type": "noul", "instructions": "...",
"criteria": {"true": "...", "false": "..."}}}}``.
``DECIDER_MODEL`` overrides the model slug.  If the exact slug is
rejected as unknown, older slug spellings are tried on the same
Decisions endpoint as a safety net.  ``DECIDER_BASE_URL`` may
override the base (``/decisions`` is appended when missing).

Enablement: setting ``DECIDER_API_KEY`` enables Decider (that is
the operator's explicit opt-in with a separate key); with only the
shared ``NVIDIA_API_KEY`` present, calls additionally require
``DECIDER_ENABLED=1`` or ``DECIDER_MODEL``.  This safety gate stops
every deployment/test run with a chat key from surprise-calling a
Preview model.
Health reports availability vs enablement honestly.  When Decider is
unavailable, callers fall back to the local router/heuristic and
users only ever see a small "Decision confidence" percentage —
never slugs, probabilities or provider details.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

DECIDER_DEFAULT_MODEL = "perplexity-ai/pplx-decider-v1.3"
DECIDER_MODEL_CHAIN = (
    DECIDER_DEFAULT_MODEL,
    "perplexity/decider-v1.3",
    "perplexity/perplexity-decider-v1.3",
    "perplexity/decider",
)
DECIDER_DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DECIDER_ENDPOINT = "https://integrate.api.nvidia.com/v1/decisions"
AGENT_CHOICES = ("knov-1b", "codemind-1b", "visionmind-1b",
                 "researchmind-1b")

_state_lock = threading.Lock()
_state: dict = {"working_model": None, "attempted_models": [],
                "last_error": None, "dead_models": set()}


class DeciderError(Exception):
    """Decider failure reduced to a safe category (+ HTTP status)."""

    def __init__(self, category: str, http_status: int | None = None):
        super().__init__(category)
        self.category = category
        self.http_status = http_status

    @property
    def detail(self) -> dict:
        return {"category": self.category, "http_status": self.http_status}


def decider_enabled() -> bool:
    flag = os.environ.get("DECIDER_ENABLED", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if flag in ("0", "false", "no", "off"):
        return False
    if os.environ.get("DECIDER_API_KEY", "").strip():
        return True
    return bool(os.environ.get("DECIDER_MODEL", "").strip())


def _api_key() -> str:
    """DECIDER_API_KEY primary, NVIDIA_API_KEY fallback (server env
    only; never asked for in chat or the browser UI)."""
    return (os.environ.get("DECIDER_API_KEY", "").strip()
            or os.environ.get("NVIDIA_API_KEY", "").strip())


def decider_status() -> dict:
    """Safe health diagnostics: names/status only, never the key."""
    with _state_lock:
        working = _state["working_model"]
        attempted = list(_state["attempted_models"])
        last_error = _state["last_error"]
    return {
        "decider": "Perplexity Decider V1.3 (NVIDIA)",
        "decider_available": bool(_api_key()),
        "decider_key_source": (
            "DECIDER_API_KEY"
            if os.environ.get("DECIDER_API_KEY", "").strip()
            else "NVIDIA_API_KEY" if _api_key() else None),
        "decider_enabled": decider_enabled() and bool(_api_key()),
        "decider_model": (
            os.environ.get("DECIDER_MODEL", "").strip()
            or working or DECIDER_MODEL_CHAIN[0]),
        "decider_working_model": working,
        "decider_attempted_models": attempted,
        "decider_last_error": last_error,
        "decision_engine": (
            "perplexity-decider-v1.3"
            if decider_enabled() and _api_key() else "local-router"),
    }


def reset_decider_state() -> None:
    with _state_lock:
        _state["working_model"] = None
        _state["attempted_models"] = []
        _state["last_error"] = None
        _state["dead_models"] = set()


def _model_chain() -> list[str]:
    pinned = os.environ.get("DECIDER_MODEL", "").strip()
    if pinned:
        return [pinned]
    with _state_lock:
        working = _state["working_model"]
        dead = set(_state["dead_models"])
    chain = []
    for model in (working, *DECIDER_MODEL_CHAIN):
        if model and model not in chain and model not in dead:
            chain.append(model)
    return chain


def _endpoint(model: str = "") -> str:
    """NVIDIA Decisions endpoint (exact default, env-overridable)."""
    base = os.environ.get("DECIDER_BASE_URL", "").strip().rstrip("/")
    if not base:
        return DECIDER_ENDPOINT
    if base.endswith("/decisions"):
        return base
    return f"{base}/decisions"


_SYSTEM = (
    "You are a structured decision classifier. Given a text state "
    "and a list of questions, answer ONLY with one JSON object, no "
    "prose, no markdown fences. Shape: {\"answers\": {\"<id>\": "
    "{\"choice\": \"<one option or null>\", \"probabilities\": "
    "{\"<option>\": 0.0}, \"score\": <number or null>, "
    "\"noul\": \"yes|no|uncertain|null\", \"confidence\": 0.0}}}. "
    "For choice questions pick exactly one listed option and give "
    "probabilities for every option summing to about 1. For score "
    "questions give a numeric score in the stated range. For noul "
    "questions answer yes, no or uncertain with probabilities. "
    "Confidence is your calibrated certainty in [0,1]."
)


def _questions_payload(questions: list[dict]) -> dict:
    """List-of-questions -> exact Decisions API questions dict.

    Each question: {"type": "choice"|"noul"|"score",
    "instructions": "...", "criteria": {...}}.  Choice criteria map
    option -> description; noul criteria are true/false descriptions;
    score criteria describe the low/high ends.
    """
    out: dict[str, dict] = {}
    for question in questions:
        qid = str(question.get("id") or "")
        if not qid:
            continue
        qtype = str(question.get("type") or "choice")
        criteria = question.get("criteria")
        if not isinstance(criteria, dict) or not criteria:
            if qtype == "noul":
                criteria = {
                    "true": question.get("true_criteria")
                    or "The statement is true / should happen.",
                    "false": question.get("false_criteria")
                    or "The statement is false / should not happen.",
                }
            elif qtype == "score":
                criteria = {
                    str(question.get("min", 0)):
                        "Lowest — unsupported or unreliable.",
                    str(question.get("max", 100)):
                        "Highest — fully grounded and reliable.",
                }
            else:
                descriptions = question.get("option_descriptions") or {}
                criteria = {
                    str(option): str(
                        descriptions.get(option) or option)
                    for option in question.get("options") or []
                }
        out[qid] = {
            "type": qtype,
            "instructions": str(
                question.get("instructions")
                or question.get("prompt") or qid),
            "criteria": criteria,
        }
    return out


def _payload(model: str, state: str, questions: list[dict]) -> dict:
    """Exact Decisions API body: {model, state, questions}."""
    return {
        "model": model,
        "state": state[:8000],
        "questions": _questions_payload(questions),
    }


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except ValueError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(cleaned[start:end + 1])
            return data if isinstance(data, dict) else None
        except ValueError:
            return None
    return None


def _clamp01(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, number))


def normalise_decisions(data: dict, questions: list[dict]) -> dict:
    """Robustly normalise provider JSON to per-question answers.

    Accepts {"answers": {...}}, {"decisions": [...]}, a bare
    {id: {...}} map, probability lists, and score/noul variants.
    Unknown/missing answers are omitted (caller falls back locally).
    """
    raw_answers: dict = {}
    if isinstance(data.get("answers"), dict):
        raw_answers = data["answers"]
    elif isinstance(data.get("decisions"), list):
        for item in data["decisions"]:
            if isinstance(item, dict) and item.get("id"):
                raw_answers[str(item["id"])] = item
    elif isinstance(data.get("decisions"), dict):
        raw_answers = data["decisions"]
    else:
        raw_answers = data
    out: dict[str, dict] = {}
    for question in questions:
        qid = str(question.get("id") or "")
        raw = raw_answers.get(qid)
        if not isinstance(raw, dict):
            continue
        options = [str(o) for o in question.get("options") or []]
        probabilities: dict[str, float] = {}
        raw_probs = raw.get("probabilities") or raw.get("probs") or {}
        if isinstance(raw_probs, dict):
            for key, value in raw_probs.items():
                prob = _clamp01(value)
                if prob is not None:
                    probabilities[str(key)] = prob
        elif isinstance(raw_probs, list):
            for option, value in zip(options, raw_probs):
                prob = _clamp01(value)
                if prob is not None:
                    probabilities[option] = prob
        total = sum(probabilities.values())
        if total > 0:
            probabilities = {k: round(v / total, 4)
                             for k, v in probabilities.items()}
        choice = raw.get("choice") or raw.get("answer") \
            or raw.get("label") or raw.get("decision")
        choice = str(choice).strip() if choice is not None else None
        if options and choice not in options:
            # Recover from probabilities when the label is off-list.
            choice = max(probabilities, key=probabilities.get) \
                if probabilities else None
            if choice not in options:
                choice = None
        score = raw.get("score")
        try:
            score = float(score) if score is not None else None
        except (TypeError, ValueError):
            score = None
        if score is not None:
            low = float(question.get("min", 0))
            high = float(question.get("max", 100))
            score = max(low, min(high, score))
        confidence = _clamp01(raw.get("confidence"))
        noul = raw.get("noul")
        if noul is None and question.get("type") == "noul":
            noul = choice
        if isinstance(noul, bool):
            noul = "yes" if noul else "no"
        noul = str(noul).strip().lower() if noul is not None else None
        if noul in ("true", "1"):
            noul = "yes"
        elif noul in ("false", "0"):
            noul = "no"
        if noul not in ("yes", "no", "uncertain"):
            # Derive from true/false probabilities when present.
            if probabilities.get("true") is not None or \
                    probabilities.get("false") is not None:
                p_true = probabilities.get("true", 0.0)
                p_false = probabilities.get("false", 0.0)
                noul = "yes" if p_true > p_false else "no"
                if confidence is None:
                    confidence = max(p_true, p_false)
            else:
                noul = None
        if confidence is None and probabilities:
            confidence = max(probabilities.values())
        if confidence is None and score is not None:
            confidence = 0.7
        out[qid] = {
            "choice": choice,
            "probabilities": probabilities,
            "score": score,
            "noul": noul,
            "confidence": round(confidence, 4)
            if confidence is not None else None,
        }
    return out


def _call_once(model: str, state: str, questions: list[dict],
               *, timeout: float) -> dict:
    request = urllib.request.Request(
        _endpoint(model),
        data=json.dumps(_payload(model, state, questions)).encode(),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "WiseNtry-AI/8.0",
            "Authorization": f"Bearer {_api_key()}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 410:
            category = "model_retired"
        elif exc.code in (401, 403):
            category = "auth"
        elif exc.code == 404:
            category = "model_not_found"
        elif exc.code == 429:
            category = "rate_limited"
        elif exc.code == 400:
            try:
                body = exc.read(2048).decode(
                    "utf-8", errors="replace").lower()
            except Exception:
                body = ""
            category = "model_not_found" if "model" in body \
                else "bad_request"
        else:
            category = "provider_error"
        raise DeciderError(category, exc.code) from None
    except (TimeoutError, urllib.error.URLError) as exc:
        reason = str(getattr(exc, "reason", exc)).lower()
        raise DeciderError(
            "timeout" if "timed out" in reason
            or isinstance(exc, TimeoutError) else "network"
        ) from None
    except ValueError:
        raise DeciderError("bad_response") from None
    if not isinstance(data, dict):
        raise DeciderError("bad_response")
    # Decisions API responses carry structured decisions directly
    # ({"decisions": {...}} / {"answers": {...}} / bare map); a
    # chat-shaped response with JSON text is also accepted.
    if any(key in data for key in ("answers", "decisions")):
        return data
    if data and all(isinstance(v, dict) for v in data.values()):
        return data
    try:
        message = data["choices"][0]["message"]
        content = message.get("content") if isinstance(message, dict) else ""
    except (KeyError, IndexError, TypeError):
        raise DeciderError("bad_response") from None
    if isinstance(content, list):
        content = "".join(
            str(part.get("text") or "") if isinstance(part, dict)
            else str(part) for part in content)
    parsed = _extract_json(str(content or ""))
    if parsed is None:
        raise DeciderError("bad_response")
    return parsed


_FALLBACK_CATEGORIES = frozenset({
    "model_not_found", "model_retired", "provider_error",
    "bad_request", "bad_response",
})


def decide(state: str, questions: list[dict],
           *, timeout: float = 4.0) -> dict:
    """Run Decider; return {answers, model, provider}.

    Raises DeciderError when disabled/unconfigured/unavailable —
    callers must fall back to the local router/heuristic.
    """
    if not _api_key():
        raise DeciderError("not_configured")
    if not decider_enabled():
        raise DeciderError("not_enabled")
    chain = _model_chain()
    if not chain:
        raise DeciderError("model_retired", 410)
    last_error = DeciderError("provider_error")
    deadline = time.monotonic() + max(timeout, 6.0)  # v10.2
    for model in chain:
        remaining = deadline - time.monotonic()
        if remaining < 1:
            raise DeciderError("timeout")
        with _state_lock:
            if model not in _state["attempted_models"]:
                _state["attempted_models"].append(model)
        try:
            data = _call_once(model, state, questions, timeout=min(timeout, remaining))
            answers = normalise_decisions(data, questions)
            if not answers:
                raise DeciderError("bad_response")
        except DeciderError as exc:
            last_error = exc
            with _state_lock:
                _state["last_error"] = exc.category
                if exc.category == "model_retired":
                    _state["dead_models"].add(model)
            if exc.category in _FALLBACK_CATEGORIES:
                continue
            raise
        with _state_lock:
            _state["working_model"] = model
            _state["last_error"] = None
        return {"answers": answers, "model": model,
                "provider": "nvidia-perplexity-decider"}
    raise last_error


# ------------------------------------------------------------------
# Local fallback decisions (always available, no network)
# ------------------------------------------------------------------

_INTENT_AGENT = {
    "coding": "codemind-1b",
    "image_generate": "visionmind-1b",
    "research": "researchmind-1b",
}
_STRONG_INTENTS = frozenset({
    "coding", "image_generate", "research", "greeting", "thanks",
    "help", "conversation", "creative", "cv", "image",
})


def local_routing_decision(intent: str) -> dict:
    """Local-router routing answer in Decider shape."""
    choice = _INTENT_AGENT.get(intent, "knov-1b")
    confidence = 0.92 if intent in _STRONG_INTENTS else 0.72
    rest = (1.0 - confidence) / 3
    probabilities = {agent: round(rest, 4) for agent in AGENT_CHOICES}
    probabilities[choice] = confidence
    return {"choice": choice, "probabilities": probabilities,
            "score": None, "noul": None, "confidence": confidence,
            "source": "local-router"}


def routing_question() -> dict:
    return {
        "id": "agent_route", "type": "choice",
        "options": list(AGENT_CHOICES),
        "instructions": "Which WiseNtry agent should answer this "
                        "user message?",
        "criteria": {
            "knov-1b": "Documents, general questions, chat, "
                           "CV/document help.",
            "codemind-1b": "Coding only: write, debug, explain or "
                           "refactor code, SQL, algorithms.",
            "visionmind-1b": "Image generation only: create/draw/"
                             "generate a picture.",
            "researchmind-1b": "Research: latest/current news, "
                               "compare options, investigate with "
                               "evidence.",
        },
    }
