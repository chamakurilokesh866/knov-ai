"""Web app + JSON API, standard library only (``http.server``).

Run with ``python -m rag serve --port 8000``. The single-page app UI
is embedded in ``rag/ui.py`` (no build step, no external assets for
the core UI; OCR libraries load lazily from a CDN only when a user
uploads an image or scanned PDF). All user/document text is rendered
in the browser through ``textContent`` — never ``innerHTML``.

API:
- ``GET  /``                     the app
- ``GET  /api/health``           status, corpus size, feature flags
- ``GET  /api/sources``          user library only (uploads; backend
                                  corpus/dataset inventory is never exposed)
- ``POST /api/ask``              {question, model, top_k, source, session_id, history, images, chat_id?}
- ``POST /api/ask/stream``       same body, SSE meta/progress/delta/done
                                  events (v11: progress stages with
                                  percent; image queued/generating/
                                  refining, research searching/reading/
                                  writing, done at 100)

v6 dashboard (cookie session ``wisentry_session``, HttpOnly,
SameSite=Lax; authed mutations need header ``X-WiseNtry-Request: 1``):
- ``POST /api/auth/signup|login`` {email, password, name?} -> {ok, user} + cookie
- ``POST /api/auth/logout``       -> {ok}, clears the cookie
- ``GET  /api/auth/me``           -> {user|null}
- ``GET/POST /api/chats``, ``GET/DELETE /api/chats/{id}``
- ``GET /api/documents``, ``DELETE /api/documents/{id}``
- ``GET/POST /api/memory``, ``DELETE /api/memory/{id}``
- ``GET  /api/stats``             dashboard counts + recent activity

Persistence is Supabase Postgres via PostgREST when
``SUPABASE_URL`` + ``SUPABASE_SERVICE_ROLE_KEY`` are set in the
server environment, else a local SQLite fallback (see rag/db.py).
Guests keep working exactly as before. Signed-in asks may pass
``chat_id`` (created first via POST /api/chats); the server then
saves the user+assistant messages and returns ``chat_id``.
"Generate an image of X" uses rag/imagegen.py when configured.

``model`` selects the WiseNtry model: only ``knov-1b``
(case-insensitive; missing defaults to it) is available;
``knov-2b`` / ``knov-3b`` return HTTP 400 "coming soon" and
unknown models return HTTP 400. ``GET /api/health`` reports the
model and feature flags for the UI.

Security: every response carries CSP + hardening headers (see
``SECURITY_HEADERS``), requests are rate-limited per client IP
(ask/stream 30/min, upload 10/min, general 120/min -> HTTP 429),
bodies are size-capped, errors are generic JSON (no stack traces,
no key echo), and CORS is same-origin only (no
``Access-Control-Allow-Origin`` is ever emitted; OPTIONS -> 405).
- ``GET  /api/tools``            166-tool backend catalog
- ``POST /api/tools/route``      prompt -> selected backend tool
- ``POST /api/tools/run``        run one backend tool (files as base64)
- ``POST /api/task/files``       attach files to a pending chat task
- ``POST /api/task/confirm``     confirm/cancel a pending chat task
- ``POST /api/image-edit``       Image Studio pixel edits (Pillow)
- ``POST /api/upload``           {session_id, filename, content_base64 | text}
- ``DELETE /api/session``        ?session_id=... clears uploads
- ``POST /api/session/clear``    {session_id}

Uploads live only in server memory for the session (TTL + caps, see
``rag/uploads.py``). The AI key comes only from server environment
variables set by the operator (e.g. in the Render dashboard); any
``llm``/``api_key`` fields sent by a client are ignored, and the key
is never exposed, stored in the browser or logged.
"""

from __future__ import annotations

import base64
import binascii
import gzip
import hashlib
import hmac
import html
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .answer import (
    ABSTAIN_MESSAGE,
    CONFIDENCE_THRESHOLD,
    GENERAL_LABEL,
    AIError,
    Answer,
    Citation,
    ai_status,
    ai_suggestions,
    answer_question,
    call_ai,
    chat_answer,
    confidence_score,
    env_llm_config,
    extractive_answer,
    format_citations,
    general_messages,
    online_answer,
    deepseek_status,
    gpt_oss_status,
    set_requested_provider,
    stream_chat_text,
)
from .db import (
    SESSION_TTL_DAYS,
    DbError,
    Store,
    hash_password,
    hash_token,
    new_session_token,
    public_user,
    session_expiry,
    store_from_env,
    valid_email,
    verify_password,
)
from .imagegen import (
    ImageGenError,
    generate_image,
    generate_images,
    image_generation_configured,
    image_options,
    image_status,
)
from .features import (
    cv_job_match,
    document_xray,
    exam_cards,
    export_markdown,
    export_pdf,
    export_share_card,
    parse_whatsapp_payload,
    poster_copy,
    smart_suggestions,
    trust_panel,
    truth_score,
)
from .languages import (
    abstain_message,
    INDIAN_LANGUAGE_CODES,
    LANGUAGE_CODES,
    public_languages,
    resolve_reply_language_detail,
)
from .verify import detect_correction
from .doc_tools import analyze_table, compare_documents, extract_fields
from .tools import ToolError, route_prompt, run_tool, tool_catalog
from .specialist_tools import (abstain_message, public_view,
                               route_specialist, specialist_status)
from .taskflow import (OCR_LANG_STRING, TaskStore, cancelled_message,
                       detect_task, done_message, execute_task, is_no,
                       is_yes, server_tesseract_langs)
from .image_edit import ImageEditError, edit_image
from .unicode_pdf import available as unicode_pdf_available
from .webresearch import search_sources
from .scope import prune_answer
from .version import DISPLAY_VERSION, RELEASE_VERSION
from .lid import lid_status
from .voice_live import (voice_connect_src, voice_session,
                         voice_status)
from .enterprise import (EnterpriseStore, enterprise_status,
                         is_admin as enterprise_is_admin)
from .advanced import (advanced_catalog, check_computer_action,
                       extract_memories, offline_manifest,
                       plan_workflow, recall_memories, resolve_sync,
                       run_eval, run_workflow, translate_chunk,
                       whatsapp_reply)
from .research_relevance import (filter_sources, synthesize,
                                 understand_query)
from .research import (
    RESEARCH_GENERAL_LABEL,
    RESEARCHMIND_ID,
    RESEARCHMIND_NAME,
    ResearchError,
    call_perplexity,
    ensure_research_sections,
    looks_like_research_abstention,
    perplexity_config,
    research_status,
)
from .decider import (
    DeciderError,
    decide,
    decider_enabled,
    decider_status,
    local_routing_decision,
    routing_question,
)
from .router import (AI_LABELS, SOURCE_LABELS, classify,
                     is_complex_reasoning, resolve_agent)
from .text import tokenize
from .images import search_images, wants_images
from .model import (
    CODEMIND_ID,
    CODEMIND_NAME,
    VISIONMIND_ID,
    VISIONMIND_NAME,
    COMING_SOON_MODELS,
    DEEPSEEK_ID,
    DEEPSEEK_NAME,
    GPT_OSS_ID,
    GPT_OSS_NAME,
    MODEL_ID,
    MODEL_NAME,
)
from .model_registry import model_registry_summary
from .feedback import record_feedback, record_preference, export_training
from .ingest import ingest_many
from .retrieval import HybridRetriever
from .ui import INDEX_HTML
from .uploads import (
    IMAGE_SUFFIXES,
    SUPPORTED_SUFFIXES,
    MAX_TEXT_CHARS,
    MAX_UPLOAD_BYTES,
    SessionStore,
    UploadError,
    clean_ocr_text,
    extract_upload_text,
    safe_filename,
    valid_session_id,
    validate_upload_bytes,
)

MAX_ASK_BODY_BYTES = 128 * 1024
# Base64 inflates by ~4/3; allow a 10 MB file plus JSON overhead.
MAX_UPLOAD_BODY_BYTES = int(MAX_UPLOAD_BYTES * 1.4) + 64 * 1024
MAX_QUESTION_CHARS = 8000  # room for pasted code (v5)
UPLOADS_SOURCE = "__uploads__"
SESSION_COOKIE = "wisentry_session"
LEGACY_SESSION_COOKIE = "knov_session"  # pre-rename, read-only fallback

def research_plan(question: str) -> str:
    """One friendly plan sentence shown before research starts."""
    q = " ".join(str(question or "").split()).strip(" ?")
    topic = understand_query(q).display_topic or q
    topic = topic[:140] + ("…" if len(topic) > 140 else "")
    low = q.lower()
    if any(w in low for w in ("compare", " vs ", "versus", "rank", "best", "alternative")):
        return (f"I'll compare {topic}, check what the relevant "
                "sources say, then rank the options with citations.")
    return (f"I'll research {topic}, check what reliable sources say, "
            "then summarise it for you with citations.")

def normalize_research_sources(items) -> list[dict]:
    """Real sources only: dedupe by URL, derive domain + favicon."""
    import urllib.parse as _up
    out, seen = [], set()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        domain = _up.urlparse(url).hostname or str(item.get("source") or "")
        out.append({
            "number": len(out) + 1,
            "title": str(item.get("title") or domain or "Web source")[:200],
            "url": url, "domain": domain,
            "source": "Source checked",
            "snippet": str(item.get("snippet") or "")[:500],
            "favicon": f"https://{domain}/favicon.ico" if domain else "",
            "relevance": item.get("relevance"),
        })
    return out
CSRF_HEADER = "X-WiseNtry-Request"
MAX_SMALL_BODY_BYTES = 32 * 1024  # auth / chats / memory payloads
MAX_TOOL_BODY_BYTES = 28 * 1024 * 1024  # base64 files for backend tools
MAX_MEMORY_CHARS = 1000
MAX_TITLE_CHARS = 120

# Content-Security-Policy. The UI is one embedded HTML file with
# inline <script>/<style>, so script-src/style-src need
# 'unsafe-inline' (a nonce would require templating the embedded
# page per request; user/document text is rendered via textContent,
# never innerHTML, which is the actual XSS boundary). Everything
# else is tight: only jsdelivr may serve scripts/workers (the lazily
# loaded tesseract.js / pdf.js OCR libraries), tessdata may serve
# OCR language data to the worker, and img-src allows https: because
# Openverse thumbnails come from arbitrary source hosts (Wikimedia,
# Flickr, WordPress, Pexels, ...) — images cannot execute script,
# and restricting to a host list would break legitimate thumbnails.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' blob: https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob: https:; "
    "font-src 'self' data:; "
    "connect-src 'self' https://cdn.jsdelivr.net https://tessdata.projectnaptha.com "
    + voice_connect_src() + "; "
    "worker-src 'self' blob: https://cdn.jsdelivr.net; "
    "media-src 'self' blob:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)

SECURITY_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(self), geolocation=(), payment=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}

# Per-IP fixed-window rate limits (requests per minute).
DEFAULT_RATE_LIMITS = {"ask": 30, "upload": 10, "general": 120, "auth": 10, "tools": 20, "voice": 10}


class RateLimiter:
    """Thread-safe in-memory per-IP rate limiter (fixed 60s windows).

    Limits and clock are injectable for tests; ``reset()`` clears all
    counters. ``check`` returns ``(allowed, retry_after_seconds)``.
    """

    def __init__(self, limits: dict | None = None, *, window_seconds: float = 60.0,
                 clock=time.monotonic):
        self.limits = dict(limits or DEFAULT_RATE_LIMITS)
        self.window_seconds = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str], tuple[float, int]] = {}

    def check(self, client: str, bucket: str) -> tuple[bool, int]:
        limit = self.limits.get(bucket)
        if limit is None:
            return True, 0
        now = self._clock()
        key = (client, bucket)
        with self._lock:
            window_start, count = self._buckets.get(key, (now, 0))
            if now - window_start >= self.window_seconds:
                window_start, count = now, 0
            count += 1
            self._buckets[key] = (window_start, count)
            # Opportunistic cleanup so the dict cannot grow unbounded.
            if len(self._buckets) > 4096:
                self._buckets = {
                    k: v for k, v in self._buckets.items()
                    if now - v[0] < self.window_seconds
                }
            if count > limit:
                retry = int(self.window_seconds - (now - window_start)) + 1
                return False, max(retry, 1)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def validate_model(payload: dict) -> tuple[str | None, tuple[int, dict] | None]:
    """Resolve the requested WiseNtry model (interface contract).

    Missing model defaults to WiseNtry-1B (back-compat). Available
    (case-insensitive): ``auto`` (router picks WiseNtry-1B or the
    CodeMind-1B for coding, VisionMind-1B for image generation),
    ``knov-1b``, ``codemind-1b``, ``visionmind-1b`` and
    ``researchmind-1b``; ``mode`` is accepted as an alias field. 2B/3B
    are "coming soon" (HTTP 400, friendly JSON); anything else is
    an unknown-model 400.
    """
    raw = payload.get("model")
    if raw is None:
        raw = payload.get("mode")
    if raw is None:
        return MODEL_ID, None
    if not isinstance(raw, str) or not raw.strip():
        return None, (400, {
            "error": f"Unknown model. Available: auto, {MODEL_NAME} ({MODEL_ID}), "
                f"{CODEMIND_NAME} ({CODEMIND_ID}), "
                f"{VISIONMIND_NAME} ({VISIONMIND_ID}), "
                f"{RESEARCHMIND_NAME} ({RESEARCHMIND_ID}), "
                f"{DEEPSEEK_NAME} ({DEEPSEEK_ID}), "
                f"{GPT_OSS_NAME} ({GPT_OSS_ID}).",
            "code": "unknown_model",
        })
    model_id = raw.strip().lower()
    if model_id in ("wisentry-1b", "wisentry"):
        model_id = MODEL_ID  # display renamed; backend id unchanged
    if model_id in ("auto", MODEL_ID, CODEMIND_ID, VISIONMIND_ID,
                    RESEARCHMIND_ID, DEEPSEEK_ID, GPT_OSS_ID):
        return model_id, None
    if model_id in COMING_SOON_MODELS:
        name = COMING_SOON_MODELS[model_id]
        return None, (400, {
            "error": (
                f"{name} is coming soon and is not available yet. "
                f"Please use {MODEL_NAME} ({MODEL_ID}) for now."
            ),
            "code": "model_coming_soon",
            "model": name,
        })
    return None, (400, {
        "error": (
            f"Unknown model '{raw.strip()[:64]}'. "
            f"Available: auto, {MODEL_NAME} ({MODEL_ID}), "
            f"{CODEMIND_NAME} ({CODEMIND_ID}), "
            f"{VISIONMIND_NAME} ({VISIONMIND_ID}), "
            f"{RESEARCHMIND_NAME} ({RESEARCHMIND_ID}), "
                f"{DEEPSEEK_NAME} ({DEEPSEEK_ID}), "
            f"{GPT_OSS_NAME} ({GPT_OSS_ID})."
        ),
        "code": "unknown_model",
    })


def escape_html(text: str) -> str:
    """Escape text for safe interpolation into HTML."""
    return html.escape(str(text), quote=True)


# ---------------------------------------------------------------------------
# v6 auto-memory: "remember that X" / "my name is X" / "I prefer X"
# ---------------------------------------------------------------------------

_REMEMBER_RE = re.compile(
    r"^(?:please\s+)?remember\s+(?:that\s+)?(.+)$", re.IGNORECASE)
_NAME_RE = re.compile(
    r"^(?:hi[,!]?\s+)?my name is\s+([A-Za-zÄÖÜäöüß][\wÄÖÜäöüß' -]{0,60})$",
    re.IGNORECASE)
_PREFER_RE = re.compile(
    r"^i\s+(?:prefer|like|love)\s+(.+)$", re.IGNORECASE)
_LIVE_RE = re.compile(r"^i\s+live\s+in\s+(.+)$", re.IGNORECASE)
_FAVOURITE_RE = re.compile(
    r"^my\s+(favou?rite\s+[\w ]{1,30}?)\s+is\s+(.+)$", re.IGNORECASE)
_RECALL_PHRASES = (
    "what is my name", "what's my name", "whats my name",
    "what do you remember", "what do you know about me",
    "remember about me", "my preferences", "what do i prefer",
    "what do i like", "where do i live", "my favourite",
    "my favorite", "about me",
)
_PERSONAL_MARKERS = frozenset({
    "my", "me", "i", "mine", "prefer", "preference", "preferences",
    "favourite", "favorite", "name", "remember", "live", "lives",
})


def extract_memory(question: str) -> str | None:
    """Memory text to save from a statement, or None.

    Only short, statement-shaped messages count — a compound
    question ("my name is X, what is the capital...?") is answered,
    not memorised.
    """
    text = (question or "").strip().strip(".!…")
    if not text or "?" in text or len(text) > 300:
        return None
    match = _REMEMBER_RE.match(text)
    if match:
        captured = match.group(1).strip().strip(".!…")
        if captured:
            return captured[0].upper() + captured[1:]
        return None
    match = _NAME_RE.match(text)
    if match:
        return f"User's name is {match.group(1).strip()}"
    match = _FAVOURITE_RE.match(text)
    if match:
        return (f"User's {match.group(1).strip().lower()} is "
                f"{match.group(2).strip()}")
    match = _PREFER_RE.match(text)
    if match and len(text.split()) <= 14:
        return f"User prefers {match.group(1).strip()}"
    match = _LIVE_RE.match(text)
    if match and len(text.split()) <= 10:
        return f"User lives in {match.group(1).strip()}"
    return None


def _relevant(question: str, texts: list[str], *, limit: int) -> list[int]:
    """Indexes of texts relevant to the question (token overlap)."""
    q_tokens = set(tokenize(question))
    scored = []
    for index, text in enumerate(texts):
        overlap = len(q_tokens & set(tokenize(text)))
        if overlap:
            scored.append((-overlap, index))
    scored.sort()
    return [index for _score, index in scored[:limit]]


# Verified against when the email is unknown (login timing parity).
_DUMMY_PASSWORD_HASH = hash_password("wisentry-dummy-password")


def _public_image_status(status: dict | None = None) -> dict:
    """Client-visible image status: generic, no provider/model."""
    st = status or image_status()
    return {"configured": bool(st.get("configured")),
            "status": st.get("status") or "not_configured",
            "provider": "third-party" if st.get("configured") else None,
            "model": None, "working_model": None,
            "attempted_models": [], "candidate_models": [],
            "key_source": None}


class RagWebApp:
    """Transport-independent API logic (unit-testable without sockets)."""

    def __init__(
        self,
        retriever: HybridRetriever,
        session_store: SessionStore | None = None,
        db_store: Store | None = None,
    ):
        self.retriever = retriever
        self._sources = sorted({c.source for c in retriever.chunks})
        self.sessions = session_store or SessionStore(retriever.chunks)
        # v6 persistence: Supabase (env) or SQLite fallback. A broken
        # config must never stop guest mode: db=None, health says so.
        self.db_error: str | None = None
        if db_store is not None:
            self.db: Store | None = db_store
        else:
            try:
                self.db = store_from_env()
            except DbError as exc:
                self.db = None
                self.db_error = exc.category
        # Which DB documents are loaded into each user's session
        # retriever: user_id -> signature tuple (see _ensure_user_docs).
        self._loaded_docs: dict[object, tuple] = {}
        self._loaded_docs_lock = threading.Lock()
        # Cached DB ping for health. v10.1: health NEVER blocks on
        # the DB — ping runs in a background thread, health waits at
        # most 0.25s for a fresh result and otherwise returns the
        # cached status ("unknown" before the first ping lands).
        self._db_ping: tuple[float, bool | None] = (0.0, None)
        self._db_ping_lock = threading.Lock()
        self._db_ping_thread: threading.Thread | None = None
        # Small response cache: repeated questions (example chips,
        # regenerate) answer instantly.
        self._cache: dict[str, tuple[float, dict]] = {}
        self._cache_lock = threading.Lock()
        # Per-IP rate limiting (enforced in the HTTP handler, where
        # the client address is known). Tests may tighten
        # ``app.rate_limiter.limits`` or call ``.reset()``.
        self.rate_limiter = RateLimiter()
        # v15.4 server-side task orchestration (ask -> files ->
        # confirm -> backend pipeline -> download in chat).
        self.tasks = TaskStore()
        # Enterprise: API keys / KB / webhooks / analytics (SQLite,
        # on-prem friendly; see rag/enterprise.py, docs/ENTERPRISE.md).
        try:
            self.enterprise = EnterpriseStore()
        except Exception:
            self.enterprise = None

    @classmethod
    def from_directories(
        cls, corpus: str | Path, datasets: str | Path | None = None
    ) -> "RagWebApp":
        sources: list[tuple[str | Path, str]] = [(corpus, "corpus")]
        if datasets:
            sources.append((datasets, "dataset"))
        chunks = ingest_many(sources)
        if not chunks:
            raise ValueError("No chunks produced from corpus/datasets")
        return cls(HybridRetriever(chunks))

    # -- read endpoints ----------------------------------------------------

    def _db_status(self) -> str:
        """Instant DB status for /api/health (v10.1).

        A slow/hung DB (e.g. Supabase ping with a 10s socket
        timeout) must never hang health or the UI. The ping runs
        in a daemon thread; health waits <=0.25s for a fresh
        result (fast DBs still report ok/unavailable immediately)
        and otherwise returns the cached value, or "unknown"
        before the first ping completes. No external network call
        is made on the health request path itself.
        """
        if self.db is None:
            return "not_configured"
        now = time.time()
        with self._db_ping_lock:
            checked_at, ok = self._db_ping
            thread = self._db_ping_thread
            if now - checked_at <= 30 and ok is not None:
                return "ok" if ok else "unavailable"
            if thread is None or not thread.is_alive():
                def _ping() -> None:
                    try:
                        result = bool(self.db.ping())
                    except Exception:
                        result = False
                    with self._db_ping_lock:
                        self._db_ping = (time.time(), result)
                thread = threading.Thread(
                    target=_ping, name="db-health-ping", daemon=True)
                self._db_ping_thread = thread
                thread.start()
        thread.join(timeout=0.25)
        with self._db_ping_lock:
            _checked_at, ok = self._db_ping
        if ok is None:
            return "unknown"
        return "ok" if ok else "unavailable"

    def health(self) -> dict:
        # v10.1: instant — env/state reads only, DB status cached/
        # background-pinged, no provider/network probes.
        db_kind = self.db.kind if self.db is not None else "none"
        ai = ai_status()
        img = image_status()
        health = {
            "status": "ok",
            "version": DISPLAY_VERSION,
            "model": MODEL_NAME,
            "documents": len(self._sources),
            "chunks": len(self.retriever.chunks),
            "features": {
                "model": MODEL_NAME,
                # ai_configured + ai_status + last_ai_error (category
                # only) + ai_model in use — never the key.
                **ai,
                "upload": True,
                "ocr": "server+browser" if server_tesseract_langs() else "browser",
                "images": True,
                "auto_routing": True,
                "agents": ["auto", MODEL_NAME, CODEMIND_NAME,
                           VISIONMIND_NAME, RESEARCHMIND_NAME,
                           DEEPSEEK_NAME, GPT_OSS_NAME],
                "auto_switch": True,
                "coding": True,
                "conversation": True,
                # v6 dashboard: backend kind only — no URL, no key.
                "db": db_kind,
                "db_status": self._db_status(),
                "auth": self.db is not None,
                "memory": self.db is not None,
                "image_generation": image_generation_configured(),
                # Provider/model names only — never the key.
                "image_generation_provider": "third-party" if img["configured"] else None,
                "image_generation_model": None,
                # v7.1 slug chain diagnostics (names only, no key).
                "image_generation_working_model":
                    img["working_model"],
                "image_generation_attempted_models":
                    img["attempted_models"],
                "image_generation_candidate_models":
                    img["candidate_models"],
                # VisionMind-1B agent + its current engine (honest
                # disclosure; engine swaps via env, brand stays).
                "visionmind": VISIONMIND_NAME,
                "truth_score": True,
                "document_xray": True,
                "cv_job_match": True,
                "exam_mode": True,
                "agent_team_poster": True,
                "memory_timeline": True,
                "citation_graph": True,
                "languages": list(LANGUAGE_CODES),
                "indian_languages": list(INDIAN_LANGUAGE_CODES),
                "language_options": public_languages(),
                "agent_team": True,
                "compare_agents": True,
                "backend_tools": True,
                **specialist_status(),
                "backend_tools_count": tool_catalog()["count"],
                "backend_tools_categories": tool_catalog()["categories"],
                "task_orchestration": True,
                "ocr_languages": OCR_LANG_STRING,
                "server_ocr_languages": server_tesseract_langs(),
                "unicode_pdf": unicode_pdf_available(),
                "trust_panel": True,
                "export_answer": ["markdown", "pdf", "share_card"],
                "personalization": True,
                "privacy_mode": True,
                # WhatsApp is a webhook stub until Meta setup is
                # done by the owner (see README) — never faked.
                "whatsapp_webhook": bool(
                    os.environ.get("WHATSAPP_VERIFY_TOKEN")),
                # ResearchMind-1B engine (honest: Perplexity Sonar
                # is a separate paid API, not NVIDIA NIM) and the
                # Decider Decision Engine status. Names only.
                **research_status(fallback_engine=(
                    f"server-ai:{ai['ai_model']}+retrieval"
                    if ai["ai_configured"] else None)),
                **decider_status(),
                "smart_suggestions": True,
                "backend_sources_hidden": True,
                "health_instant": True,
                # v11 worldwide / India-first simple answers.
                "version": DISPLAY_VERSION,
                "worldwide": True,
                "india_first": True,
                "simple_mode": True,
                "auto_language": True,
                **lid_status(),
                **voice_status(),
                **enterprise_status(),
                "advanced": advanced_catalog()["count"],
                "advanced_features": [f["id"] for f in
                                      advanced_catalog()["features"]],
                "image_progress": True,
                "online_sources": perplexity_config() is not None,
                # v12 studio workspace (honest availability).
                "studios": ["chat", "research", "image", "code",
                            "design", "knowledge_vault", "agents",
                            "tools", "settings"],
                "pinned_chats": True,
                "stop_generation": True,
                "video_generation": False,
                "audio_studio": False,
                # v12.1 model audit: own models first, static
                # registry snapshot (live telemetry not connected).
                "model_registry": model_registry_summary(),
                "training_dashboard": True,
                "own_models_first": True,
                "feedback_training": True,
                "ab_preference": True,
                "compact_images": True,
                # v14 language/context/verification/honest trust.
                "correction_detection": True,
                "natural_self_correction": True,
                "deepseek_provider": True,
                "gpt_oss_provider": True,
                "answer_verification": True,
                "honest_trust_metrics": True,
                "knowledge_routing": ["general", "document",
                                      "hybrid"],
                "visionmind_engine": (
                    "third-party image provider"
                    if img["configured"] else None
                ),
            },
        }
        # v15.14: health is client-visible — genericise every
        # provider/model identifier, whatever the subsystem
        # status helpers return internally. Booleans/counts stay.
        feats = health["features"]
        for key in list(feats):
            if key in ("ai_provider", "ai_model", "model",
                       "ai_provider_effective") or isinstance(
                           feats[key], bool):
                continue
            low = key.lower()
            if any(t in low for t in ("perplexity", "nvidia",
                                      "deepseek_model", "gpt_oss_model")):
                feats[key] = bool(feats[key]) if isinstance(
                    feats[key], bool) else None
            elif low.endswith(("_provider", "_engine", "_model",
                               "_key_source")) or "attempted_models" in low \
                    or "candidate_models" in low or "working_model" in low:
                if isinstance(feats[key], list):
                    feats[key] = []
                elif feats[key]:
                    feats[key] = (None if low.endswith("_model")
                                  else "third-party")
        feats["agents"] = ["auto", MODEL_NAME, CODEMIND_NAME,
                           VISIONMIND_NAME, RESEARCHMIND_NAME,
                           "third-party model"]
        feats["model_registry"] = {
            "own_models_first": True, "third_party_labelled": True,
            "live_telemetry": False, "provider_priority": ["wisentry"],
            "models": [{"id": "knov-1b"}, {"id": "codemind-1b"},
                       {"id": "visionmind-1b"},
                       {"id": "researchmind-1b"}]}
        feats["decider"] = "WiseNtry Decider"
        feats["decision_engine"] = (
            "third-party" if feats.get("decider_enabled")
            else "local-router")
        for key in list(feats):
            low = key.lower()
            if "perplexity" in low or "nvidia" in low:
                del feats[key]
            elif low.startswith("deepseek_"):
                feats["third_party_model_a_" + key[9:]] = feats.pop(key)
            elif low.startswith("gpt_oss_"):
                feats["third_party_model_b_" + key[8:]] = feats.pop(key)
        feats["researchmind_engine"] = "server-ai+retrieval"
        feats["researchmind_provider"] = "third-party"
        return health

    def sources(self, session_id: str | None = None,
                user: dict | None = None) -> dict:
        """User Library only (v8): backend corpus/dataset inventory
        (names, kinds, passage counts) is never exposed to users.
        Health remains the owner-facing technical endpoint."""
        if user is not None:
            try:
                self._ensure_user_docs(user)
            except DbError:
                pass  # library listing must not fail on DB trouble
            uploads = self.sessions.documents_for(self._user_session_key(user))
        else:
            uploads = self.sessions.documents_for(session_id)
        # Strip internal passage counts from the user's own docs too.
        library = [{
            "source": d.get("source"),
            "title": d.get("title") or d.get("source"),
            "kind": "user_document",
            "characters": d.get("characters"),
        } for d in uploads]
        return {"sources": [], "uploads": library, "library": library}

    # -- upload ------------------------------------------------------------

    def upload(self, payload, user: dict | None = None) -> tuple[int, dict]:
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        session_id = payload.get("session_id")
        if not valid_session_id(session_id):
            return 400, {"error": "Field 'session_id' must be 8-64 chars [A-Za-z0-9_-]."}
        try:
            filename = safe_filename(payload.get("filename"))
        except UploadError as exc:
            return 400, {"error": str(exc)}
        suffix = Path(filename).suffix.lower()
        text = payload.get("text")
        if isinstance(text, str) and text.strip():
            if suffix not in SUPPORTED_SUFFIXES:
                return 400, {"error": f"Unsupported file type '{suffix or filename}'."}
            if len(text) > MAX_TEXT_CHARS:
                return 400, {"error": "Text is too large (max 2M characters)."}
            extracted = text.strip()
        elif isinstance(payload.get("content_base64"), str):
            try:
                data = base64.b64decode(payload["content_base64"], validate=True)
            except (binascii.Error, ValueError):
                return 400, {"error": "Field 'content_base64' is not valid base64."}
            if len(data) > MAX_UPLOAD_BYTES:
                return 400, {"error": "File is too large (max 10 MB)."}
            try:
                validate_upload_bytes(filename, data)
            except UploadError as exc:
                return 400, {"error": str(exc)}
            if suffix in IMAGE_SUFFIXES:
                return 200, {
                    "ok": False,
                    "needs_ocr": True,
                    "filename": filename,
                    "message": (
                        "Images are OCRed in your browser, not on the server. "
                        "The app will extract the text locally and upload only the text."
                    ),
                }
            try:
                extracted = extract_upload_text(filename, data)
            except UploadError as exc:
                return 400, {"error": str(exc)}
            if not extracted.strip():
                return 200, {
                    "ok": False,
                    "needs_ocr": True,
                    "filename": filename,
                    "message": (
                        "No extractable text found — this looks like a scanned "
                        "PDF/image. OCR will run in your browser."
                    ),
                }
        else:
            return 400, {
                "error": "Provide either 'content_base64' (file) or 'text' (pasted/OCR)."
            }
        # Signed-in uploads persist to the user's dashboard documents
        # and load into their own retriever (user-<id> session key),
        # so they survive restarts and never leak to guests/other
        # users. Guest uploads stay session-memory only, as before.
        effective_session = session_id
        persisted = None
        if user is not None and self.db is not None:
            effective_session = self._user_session_key(user)
            try:
                self._ensure_user_docs(user)
            except DbError as exc:
                return self._db_error_response(exc)
        kind = payload.get("kind")
        if kind not in ("ocr", "upload"):
            kind = "ocr" if filename.lower().endswith("-ocr.txt") else "upload"
        if kind == "ocr":
            extracted = clean_ocr_text(extracted)
        try:
            meta = self.sessions.add_document(
                effective_session, filename, extracted, kind=kind)
        except UploadError as exc:
            return 400, {"error": str(exc)}
        if user is not None and self.db is not None:
            try:
                persisted = self.db.upsert_document(
                    user["id"], filename, extracted, meta["chunks"])
                self._mark_docs_loaded(user)
            except DbError as exc:
                return self._db_error_response(exc)
            meta = {**meta, "id": persisted["id"]}
        body = {
            "ok": True,
            "needs_ocr": False,
            "document": meta,
            "uploads": self.sessions.documents_for(effective_session),
            "persisted": persisted is not None,
            "message": (
                f"Indexed {filename} ({meta['chunks']} chunks) and saved "
                "to your documents."
                if persisted is not None else
                f"Indexed {filename} ({meta['chunks']} chunks). It stays in "
                "server memory for this session only and is not saved to disk."
            ),
        }
        if persisted is not None:
            body["documents"] = self.db.list_documents(user["id"])
        return 200, body

    def clear_session(self, session_id) -> tuple[int, dict]:
        if not valid_session_id(session_id):
            return 400, {"error": "Field 'session_id' must be 8-64 chars [A-Za-z0-9_-]."}
        cleared = self.sessions.clear(session_id)
        return 200, {"ok": True, "cleared": cleared}

    # -- v6 auth + dashboard ---------------------------------------------
    # Transport-independent like the rest of the app: the handler owns
    # cookies/CSRF/rate limits, these methods own validation + storage.
    # Auth methods return (status, body, raw_session_token|None); the
    # token is only ever handed to the handler for the Set-Cookie
    # header, never serialised into a JSON body.

    @staticmethod
    def _user_session_key(user: dict) -> str:
        return f"user-{user['id']}"

    @staticmethod
    def _db_error_response(exc: DbError) -> tuple[int, dict]:
        if exc.category == "conflict":
            return 409, {
                "error": "That already exists.",
                "code": "conflict",
            }
        return 503, {
            "error": "The database is unavailable right now. "
                     "Please try again in a moment.",
            "code": "db_unavailable",
            "db_error": exc.category,
        }

    def _require_db(self) -> tuple[int, dict] | None:
        if self.db is None:
            return 503, {
                "error": "Accounts are not configured on this server.",
                "code": "db_not_configured",
            }
        return None

    @staticmethod
    def _require_user(user: dict | None) -> tuple[int, dict] | None:
        if user is None:
            return 401, {
                "error": "Please sign in to use your dashboard.",
                "code": "auth_required",
            }
        return None

    def user_from_token(self, token: str | None) -> dict | None:
        """Resolve a session cookie token; None for guest/expired.

        Raises DbError when the DB is configured but unreachable, so
        the handler can distinguish "guest" from "DB down".
        """
        if self.db is None or not token:
            return None
        return self.db.user_for_token(token)

    def _start_session(self, user: dict) -> str:
        token = new_session_token()
        self.db.create_session(user["id"], hash_token(token), session_expiry())
        return token

    @staticmethod
    def _validate_credentials(payload) -> tuple[dict | None, tuple[int, dict] | None]:
        if not isinstance(payload, dict):
            return None, (400, {"error": "Request body must be a JSON object."})
        email = valid_email(payload.get("email"))
        if email is None:
            return None, (400, {
                "error": "Field 'email' must be a valid email address.",
                "code": "invalid_email",
            })
        password = payload.get("password")
        if not isinstance(password, str) or len(password) < 8:
            return None, (400, {
                "error": "Field 'password' must be at least 8 characters.",
                "code": "weak_password",
            })
        if len(password) > 128:
            return None, (400, {"error": "Field 'password' is too long."})
        name = payload.get("name")
        if name is not None and not isinstance(name, str):
            return None, (400, {"error": "Field 'name' must be a string."})
        name = (name or "").strip()[:80] or email.split("@")[0]
        return {"email": email, "password": password, "name": name}, None

    def auth_signup(self, payload) -> tuple[int, dict, str | None]:
        error = self._require_db()
        if error:
            return error[0], error[1], None
        creds, error = self._validate_credentials(payload)
        if error:
            return error[0], error[1], None
        try:
            if self.db.get_user_by_email(creds["email"]) is not None:
                return 409, {
                    "error": "An account with this email already exists. "
                             "Try signing in.",
                    "code": "email_taken",
                }, None
            user = self.db.create_user(
                creds["email"], creds["name"],
                hash_password(creds["password"]))
            token = self._start_session(user)
        except DbError as exc:
            if exc.category == "conflict":
                return 409, {
                    "error": "An account with this email already exists. "
                             "Try signing in.",
                    "code": "email_taken",
                }, None
            status, body = self._db_error_response(exc)
            return status, body, None
        return 201, {"ok": True, "user": public_user(user)}, token

    def auth_login(self, payload) -> tuple[int, dict, str | None]:
        error = self._require_db()
        if error:
            return error[0], error[1], None
        creds, error = self._validate_credentials(payload)
        if error:
            return error[0], error[1], None
        try:
            user = self.db.get_user_by_email(creds["email"])
            # Verify against a dummy hash for unknown emails too, so
            # timing does not reveal which emails have accounts.
            stored = user["password_hash"] if user else _DUMMY_PASSWORD_HASH
            ok = verify_password(creds["password"], stored)
            if user is None or not ok:
                return 401, {
                    "error": "Email or password is incorrect.",
                    "code": "invalid_credentials",
                }, None
            token = self._start_session(user)
            self._ensure_user_docs(user)
        except DbError as exc:
            status, body = self._db_error_response(exc)
            return status, body, None
        return 200, {"ok": True, "user": public_user(user)}, token

    def auth_logout(self, token: str | None) -> tuple[int, dict]:
        if self.db is not None and token:
            try:
                self.db.delete_session(hash_token(token))
            except DbError:
                pass  # cookie is cleared regardless
        return 200, {"ok": True}

    def auth_me(self, user: dict | None) -> tuple[int, dict]:
        return 200, {"user": public_user(user)}

    # -- user documents in the retriever ----------------------------------

    def _docs_signature(self, documents: list[dict]) -> tuple:
        return tuple(sorted(
            (str(d["id"]), d["filename"], d.get("characters") or 0,
             d.get("chunks") or 0, str(d.get("created_at") or ""))
            for d in documents
        ))

    def _mark_docs_loaded(self, user: dict) -> None:
        documents = self.db.list_documents(user["id"])
        with self._loaded_docs_lock:
            self._loaded_docs[user["id"]] = self._docs_signature(documents)

    def _ensure_user_docs(self, user: dict) -> list[dict]:
        with self._loaded_docs_lock:
            return self._ensure_user_docs_locked(user)

    def _ensure_user_docs_locked(self, user: dict) -> list[dict]:
        """Load the user's DB documents into their session retriever.

        Reloads only when the DB signature changed (upload/delete/
        another instance), so asks stay cheap. Returns the document
        metadata list (no text).
        """
        if self.db is None:
            return []
        documents = self.db.list_documents(user["id"], include_text=True)
        signature = self._docs_signature(documents)
        if self._loaded_docs.get(user["id"]) == signature:
            return [{k: v for k, v in d.items() if k != "text"}
                    for d in documents]
        self._loaded_docs[user["id"]] = signature
        key = self._user_session_key(user)
        self.sessions.clear(key)
        for document in documents:
            text = (document.get("text") or "").strip()
            if not text:
                continue
            try:
                self.sessions.add_document(key, document["filename"], text)
            except UploadError:
                continue  # oversized legacy doc: skip, never crash ask
        return [{k: v for k, v in d.items() if k != "text"}
                for d in documents]

    # -- chats --------------------------------------------------------------

    def list_chats(self, user: dict | None) -> tuple[int, dict]:
        error = self._require_user(user) or self._require_db()
        if error:
            return error
        try:
            chats = self.db.list_chats(user["id"])
        except DbError as exc:
            return self._db_error_response(exc)
        return 200, {"chats": [{
            "id": c["id"],
            "title": c.get("title") or "New chat",
            "created_at": c.get("created_at"),
            "updated_at": c.get("updated_at"),
            "message_count": int(c.get("message_count") or 0),
        } for c in chats]}

    def create_chat(self, user: dict | None, payload) -> tuple[int, dict]:
        error = self._require_user(user) or self._require_db()
        if error:
            return error
        if payload is not None and not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        title = (payload or {}).get("title")
        if title is not None and not isinstance(title, str):
            return 400, {"error": "Field 'title' must be a string."}
        title = (title or "").strip()[:MAX_TITLE_CHARS] or "New chat"
        try:
            chat = self.db.create_chat(user["id"], title)
        except DbError as exc:
            return self._db_error_response(exc)
        return 201, {"chat": {
            "id": chat["id"], "title": chat.get("title") or title,
            "created_at": chat.get("created_at"),
            "updated_at": chat.get("updated_at"),
            "message_count": 0,
        }}

    def get_chat(self, user: dict | None, chat_id) -> tuple[int, dict]:
        error = self._require_user(user) or self._require_db()
        if error:
            return error
        try:
            chat = self.db.get_chat(user["id"], chat_id)
            if chat is None:
                return 404, {"error": "Chat not found.", "code": "not_found"}
            messages = self.db.list_messages(user["id"], chat_id)
        except DbError as exc:
            return self._db_error_response(exc)
        return 200, {
            "chat": {
                "id": chat["id"],
                "title": chat.get("title") or "New chat",
                "created_at": chat.get("created_at"),
                "updated_at": chat.get("updated_at"),
                "message_count": len(messages),
            },
            "messages": [{
                "id": m["id"], "role": m["role"],
                "content": m["content"],
                "created_at": m.get("created_at"),
            } for m in messages],
        }

    def delete_chat(self, user: dict | None, chat_id) -> tuple[int, dict]:
        error = self._require_user(user) or self._require_db()
        if error:
            return error
        try:
            deleted = self.db.delete_chat(user["id"], chat_id)
        except DbError as exc:
            return self._db_error_response(exc)
        if not deleted:
            return 404, {"error": "Chat not found.", "code": "not_found"}
        return 200, {"ok": True, "deleted": True}

    def add_message(self, user: dict, chat_id, role: str, content: str) -> dict:
        """Internal: persist one message of an owned chat (ask flow)."""
        return self.db.add_message(user["id"], chat_id, role, content)

    # -- documents ------------------------------------------------------------

    def list_documents(self, user: dict | None) -> tuple[int, dict]:
        error = self._require_user(user) or self._require_db()
        if error:
            return error
        try:
            documents = self.db.list_documents(user["id"])
        except DbError as exc:
            return self._db_error_response(exc)
        return 200, {"documents": [{
            "id": d["id"], "filename": d["filename"],
            "characters": d.get("characters") or 0,
            "chunks": d.get("chunks") or 0,
            "created_at": d.get("created_at"),
        } for d in documents]}

    def delete_document(self, user: dict | None, document_id) -> tuple[int, dict]:
        error = self._require_user(user) or self._require_db()
        if error:
            return error
        try:
            deleted = self.db.delete_document(user["id"], document_id)
            if not deleted:
                return 404, {"error": "Document not found.",
                             "code": "not_found"}
            # Force the retriever reload without the deleted document.
            with self._loaded_docs_lock:
                self._loaded_docs.pop(user["id"], None)
            self._ensure_user_docs(user)
        except DbError as exc:
            return self._db_error_response(exc)
        return 200, {"ok": True, "deleted": True}

    # -- memories ---------------------------------------------------------------

    def list_memories(self, user: dict | None) -> tuple[int, dict]:
        error = self._require_user(user) or self._require_db()
        if error:
            return error
        try:
            memories = self.db.list_memories(user["id"])
        except DbError as exc:
            return self._db_error_response(exc)
        return 200, {"memories": [{
            "id": m["id"], "text": m["text"],
            "created_at": m.get("created_at"),
        } for m in memories]}

    def create_memory(self, user: dict | None, payload) -> tuple[int, dict]:
        error = self._require_user(user) or self._require_db()
        if error:
            return error
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return 400, {"error": "Field 'text' must be a non-empty string."}
        text = text.strip()
        if len(text) > MAX_MEMORY_CHARS:
            return 400, {
                "error": f"Memory is too long (max {MAX_MEMORY_CHARS} characters)."}
        try:
            memory = self.db.create_memory(user["id"], text)
        except DbError as exc:
            return self._db_error_response(exc)
        return 201, {"memory": {
            "id": memory["id"], "text": memory["text"],
            "created_at": memory.get("created_at"),
        }}

    def delete_memory(self, user: dict | None, memory_id) -> tuple[int, dict]:
        error = self._require_user(user) or self._require_db()
        if error:
            return error
        try:
            deleted = self.db.delete_memory(user["id"], memory_id)
        except DbError as exc:
            return self._db_error_response(exc)
        if not deleted:
            return 404, {"error": "Memory not found.", "code": "not_found"}
        return 200, {"ok": True, "deleted": True}

    # -- stats --------------------------------------------------------------------

    def stats(self, user: dict | None) -> tuple[int, dict]:
        # v8: user-facing stats are the user's own counts only —
        # no backend source/passage inventory.
        base = {
            "chats": 0, "documents": 0, "messages": 0, "memories": 0,
            "recent": [],
        }
        if user is None or self.db is None:
            return 200, base
        try:
            user_stats = self.db.stats(user["id"])
        except DbError as exc:
            return self._db_error_response(exc)
        return 200, {**base, **user_stats}

    # -- saved-context retrieval (memory + past chats + own documents) ----------

    def _saved_context(self, user: dict, question: str, *,
                       chat_id=None, retriever=None,
                       upload_sources: set | None = None) -> dict:
        """Relevant memories/past messages/own-doc snippets for one ask.

        Isolation: every store query filters by this user's id, and
        document snippets come only from this user's session
        retriever. Returns labelled prompt context + memory texts.
        """
        memories = self.db.list_memories(user["id"])
        memory_texts = [m["text"] for m in memories]
        picked = _relevant(question, memory_texts, limit=5)
        lowered_words = set(re.findall(r"[a-z']+", question.lower()))
        if not picked and lowered_words & _PERSONAL_MARKERS:
            # "What is my favourite colour?" vs memory "User prefers
            # blue": no token overlap, but clearly personal — offer
            # the most recent memories as labelled context.
            picked = list(range(min(5, len(memory_texts))))
        used_memories = [memory_texts[i] for i in picked]

        past = self.db.recent_messages(user["id"], limit=200)
        past = [m for m in past
                if str(m.get("chat_id")) != str(chat_id)
                and m.get("role") == "user"]
        past_texts = [str(m.get("content") or "")[:400] for m in past]
        used_past = [past_texts[i]
                     for i in _relevant(question, past_texts, limit=3)]

        doc_snippets: list[tuple[str, str]] = []
        if retriever is not None and upload_sources:
            try:
                results = retriever.search(
                    question, top_k=2, allowed_sources=upload_sources)
            except Exception:
                results = []
            for result in results:
                if result.score > 0:
                    doc_snippets.append((
                        result.chunk.source,
                        re.sub(r"\s+", " ", result.chunk.text)[:300],
                    ))

        lines: list[str] = []
        lines += [f"- Memory: {text}" for text in used_memories]
        lines += [f"- Past conversation (you said): {text}"
                  for text in used_past]
        lines += [f"- Your document '{name}': {snippet}"
                  for name, snippet in doc_snippets]
        context = None
        if lines:
            context = (
                "Saved user context (private to this signed-in user; "
                "use only when relevant to the question):\n"
                + "\n".join(lines)
            )[:4000]
        return {
            "context": context,
            "memory_used": used_memories,
            "context_used": {
                "memories": len(used_memories),
                "past_messages": len(used_past),
                "documents": len(doc_snippets),
            },
            "all_memories": memory_texts,
        }


    # -- ask ---------------------------------------------------------------

    def _prepare(self, payload, user: dict | None = None
                 ) -> tuple[dict | None, tuple[int, dict] | None]:
        """Validate an ask payload once for /api/ask and /api/ask/stream.

        ``user`` is the signed-in user (or None for guests, whose
        flow is unchanged). Signed-in asks load the user's dashboard
        documents, validate ``chat_id`` ownership, auto-save
        "remember..." memories and gather relevant saved context.
        """
        if not isinstance(payload, dict):
            return None, (400, {"error": "Request body must be a JSON object."})
        # Offline Privacy Mode: local-only guest flow — no DB
        # persistence, no memory, even when signed in.
        privacy_mode = payload.get("privacy_mode") is True
        if privacy_mode:
            user = None
        reply_language = payload.get("reply_language")
        if reply_language not in (None, "auto", *LANGUAGE_CODES):
            return None, (400, {
                "error": "Field 'reply_language' must be 'auto' or "
                         "one of: " + ", ".join(LANGUAGE_CODES) + "."})
        model_id, model_error = validate_model(payload)
        if model_error:
            return None, model_error
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            return None, (400, {"error": "Field 'question' must be a non-empty string."})
        question = question.strip()
        if len(question) > MAX_QUESTION_CHARS:
            return None, (400, {
                "error": f"Question is too long (max {MAX_QUESTION_CHARS} characters)."
            })
        top_k = payload.get("top_k", 5)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
            return None, (400, {"error": "Field 'top_k' must be an integer between 1 and 10."})
        session_id = payload.get("session_id")
        if session_id is not None and not valid_session_id(session_id):
            return None, (400, {"error": "Field 'session_id' must be 8-64 chars [A-Za-z0-9_-]."})
        # Client-supplied llm/api_key fields are deliberately ignored:
        # the AI key comes only from server environment variables.

        history = payload.get("history") or []
        if not isinstance(history, list) or len(history) > 12:
            return None, (400, {"error": "Field 'history' must be a list of at most 12 turns."})
        clean_history = []
        for turn in history:
            if isinstance(turn, dict) and turn.get("role") in ("user", "assistant"):
                content = str(turn.get("content") or "")[:2000]
                if content.strip():
                    clean_history.append({"role": turn["role"], "content": content})

        chat_id = None if privacy_mode else payload.get("chat_id")
        chat = None
        if chat_id is not None:
            if user is None or self.db is None:
                return None, (401, {
                    "error": "Please sign in to use saved chats.",
                    "code": "auth_required",
                })
            if isinstance(chat_id, bool) or not isinstance(chat_id, (int, str)) \
                    or not str(chat_id).strip():
                return None, (400, {"error": "Field 'chat_id' is invalid."})
            try:
                chat = self.db.get_chat(user["id"], chat_id)
            except DbError as exc:
                return None, self._db_error_response(exc)
            if chat is None:
                return None, (404, {
                    "error": "Chat not found.", "code": "not_found"})
            chat_id = chat["id"]
            if not clean_history:
                # Continuing a saved chat: history comes from the DB.
                try:
                    stored = self.db.list_messages(user["id"], chat_id)
                except DbError as exc:
                    return None, self._db_error_response(exc)
                clean_history = [{
                    "role": m["role"],
                    "content": str(m["content"])[:2000],
                } for m in stored[-12:]]

        effective_session = session_id
        if user is not None and self.db is not None:
            effective_session = self._user_session_key(user)
            try:
                self._ensure_user_docs(user)
            except DbError as exc:
                return None, self._db_error_response(exc)
        uploads = self.sessions.documents_for(effective_session)
        upload_sources = {d["source"] for d in uploads}
        retriever = self.sessions.retriever_for(effective_session) \
            or self.retriever

        source = payload.get("source") or None
        if source is not None and not isinstance(source, str):
            return None, (400, {"error": "Field 'source' must be a string."})
        allowed_sources: set[str] | None = None
        threshold = CONFIDENCE_THRESHOLD
        if source == UPLOADS_SOURCE:
            if not upload_sources:
                return None, (400, {"error": "No uploaded documents in this session yet."})
            allowed_sources = upload_sources
            source = None
            threshold = 0.05  # user explicitly asked about their own docs
        elif source is not None:
            if source not in self._sources and source not in upload_sources:
                return None, (400, {
                    "error": f"Unknown source '{source}'. See GET /api/sources."
                })
            if source in upload_sources:
                threshold = 0.05

        # Intent routing (v4): understand the message and pick
        # sources automatically. A manual source filter (Settings)
        # still wins; otherwise the router's topic sources are
        # searched first, with a full-corpus retry in ask/stream
        # when the routed subset is not confident.
        route = classify(
            question, has_uploads=bool(uploads),
            has_history=bool(clean_history),
        )
        # Manual ResearchMind-1B: research report for substantive
        # questions (smalltalk still chats, image/code keep agents).
        if model_id == RESEARCHMIND_ID and route.intent in (
                "document", "follow_up", "cv", "conversation",
                "creative", "image"):
            route.intent = "research"
            route.wants_images = False
        # v11 auto-language: explicit mention in the prompt wins,
        # then the picker (unless "auto"), then script/translit
        # detection, else English.
        route.language, route.language_script = \
            resolve_reply_language_detail(question, reply_language)
        # v14: corrections outrank every other intent/agent.  They
        # re-answer the original request; never research/image/
        # memory-recall the correction words themselves.
        correction = detect_correction(question, clean_history)
        if correction is not None:
            route.intent = "correction"
            route.knowledge_mode = "general"
            route.sources, route.source_labels = [], []
            route.wants_images = False
            if correction.desired_language:
                route.language = correction.desired_language
        # VisionMind-1B manual mode is image-only: a plain
        # description ("the Taj Mahal at sunrise") is an image prompt;
        # questions/coding/chat redirect to the other agents.
        visionmind_redirect = False
        if model_id == VISIONMIND_ID and route.intent != "image_generate":
            lowered_q = question.strip().lower()
            question_like = (
                lowered_q.endswith("?")
                or lowered_q.split(" ", 1)[0] in (
                    "what", "why", "how", "when", "where", "who",
                    "which", "can", "could", "is", "are", "do",
                    "does", "was", "were", "wie", "was", "warum",
                    "wann", "wo", "wer",
                )
                or route.intent in (
                    "coding", "greeting", "thanks", "help",
                    "conversation", "cv",
                )
            )
            if question_like:
                visionmind_redirect = True
            else:
                route.intent = "image_generate"
                route.image_prompt = question.strip()
                route.wants_images = False
        auto_routed = False
        if source is None and allowed_sources is None and route.sources:
            picked: set[str] = set()
            for name in route.sources:
                if name == UPLOADS_SOURCE:
                    picked |= upload_sources
                elif name in self._sources or name in upload_sources:
                    picked.add(name)
            if picked:
                allowed_sources = picked
                auto_routed = True
        if route.use_uploads and upload_sources:
            threshold = 0.05  # asking about their own CV/documents

        # Follow-up handling: short/pronoun questions inherit the last
        # user turn's terms for retrieval ("and in German?", "tell me more").
        retrieval_query = question
        last_user = next(
            (t["content"] for t in reversed(clean_history) if t["role"] == "user"),
            None,
        )
        followup_markers = {"it", "that", "this", "them", "more", "davon", "dazu", "und"}
        words = {w.strip("?.!,").lower() for w in question.split()}
        # Only genuinely follow-up-shaped messages inherit the last
        # turn; a fresh short question ("What is the capital of
        # Germany?") must not be diluted by saved-chat history (v6
        # loads history from the DB, so this matters more now).
        starts_followup = question.lower().startswith(
            ("and ", "also ", "what about", "how about", "und "))
        if last_user and (len(words) <= 5 or starts_followup
                          or words & followup_markers):
            retrieval_query = f"{last_user} {question}"

        # Explicit picture requests always fetch images (even if the
        # toggle is off — the user just asked to *see* something);
        # otherwise the toggle / visual-subject heuristic decides.
        want_images = payload.get("images")
        if route.intent == "image_generate":
            # Generation first; retrieved pictures only as a labelled
            # fallback when generation is unavailable (see ask).
            want_images = False
        elif route.wants_images:
            want_images = True
        elif not isinstance(want_images, bool):
            want_images = wants_images(question)

        active_agent, auto_switched = resolve_agent(model_id, route.intent)
        # v14.2 DeepSeek request-scoped provider (manual, or Auto
        # complex reasoning when configured). Always set/reset so
        # reused handler threads never leak the override.
        _want_ds = model_id == DEEPSEEK_ID or (
            model_id == "auto"
            and os.environ.get("DEEPSEEK_AUTO", "1") != "0"
            and route.intent not in ("image_generate", "greeting",
                                     "language", "correction")
            and (route.intent != "coding"
                 or os.environ.get("DEEPSEEK_AUTO_CODING") == "1")
            and is_complex_reasoning(question, route.intent)
            and deepseek_status()["deepseek_configured"])
        set_requested_provider("gpt-oss" if model_id == GPT_OSS_ID else "deepseek" if _want_ds else None)
        if _want_ds and model_id == "auto":
            active_agent, auto_switched = DEEPSEEK_NAME, True

        # v8 Decision Engine: Decider (when explicitly enabled with
        # DECIDER_API_KEY / DECIDER_ENABLED / DECIDER_MODEL) scores
        # agent routing with probabilities; otherwise the local
        # router decision is used.  Users only see a small
        # "Decision confidence" percentage — never slugs/probabilities.
        decision = local_routing_decision(route.intent)
        decision_source = "local-router"
        if model_id == "auto" and decider_enabled():
            try:
                result = decide(
                    f"User message: {question[:2000]}\n"
                    f"Local intent guess: {route.intent}\n"
                    f"Has uploads: {bool(uploads)}",
                    [routing_question()],
                )
                decider_answer = result["answers"].get("agent_route")
                if decider_answer and decider_answer.get("choice"):
                    decision = decider_answer
                    decision_source = "decider"
                    choice = decider_answer["choice"]
                    confidence = decider_answer.get("confidence") or 0
                    # Strong local intents (coding/image/research/
                    # smalltalk) are never overridden; Decider may
                    # reroute ambiguous messages in Auto mode.
                    if confidence >= 0.55 and route.intent in (
                            "document", "follow_up", "cv",
                            "conversation", "creative"):
                        agent_by_choice = {
                            "knov-1b": MODEL_NAME,
                            "codemind-1b": CODEMIND_NAME,
                            "visionmind-1b": VISIONMIND_NAME,
                            "researchmind-1b": RESEARCHMIND_NAME,
                        }
                        intent_by_choice = {
                            "codemind-1b": "coding",
                            "visionmind-1b": "image_generate",
                            "researchmind-1b": "research",
                        }
                        if choice in intent_by_choice:
                            route.intent = intent_by_choice[choice]
                            if choice == "visionmind-1b":
                                route.image_prompt = question
                                route.image_query = question
                                want_images = False
                            active_agent = agent_by_choice[choice]
                            auto_switched = True
            except DeciderError:
                pass  # local router fallback, by design
        decision_confidence = decision.get("confidence")
        if decision_confidence is None and decision.get("probabilities"):
            decision_confidence = max(decision["probabilities"].values())

        # v6 auto-memory + saved context (signed-in only). A pure
        # "remember.../my name is.../I prefer..." statement is saved
        # and acknowledged directly; a recall question ("what is my
        # name?") is answered from saved memories without needing AI.
        memory_saved = None
        saved = {"context": None, "memory_used": [],
                 "context_used": {"memories": 0, "past_messages": 0,
                                  "documents": 0},
                 "all_memories": []}
        direct_answer = None
        memory_text = extract_memory(question)
        if model_id not in (CODEMIND_ID, VISIONMIND_ID,
                            RESEARCHMIND_ID, DEEPSEEK_ID) \
                and route.intent not in ("image_generate", "research",
                                         "correction", "language"):
            if memory_text and user is not None and self.db is not None:
                try:
                    self.db.create_memory(user["id"], memory_text)
                except DbError as exc:
                    return None, self._db_error_response(exc)
                memory_saved = memory_text
                direct_answer = (
                    f"Saved to your memory: {memory_text}. "
                    "You can see or delete it anytime in your dashboard."
                )
            elif memory_text and user is None:
                direct_answer = (
                    "I can remember that for you once you sign in — "
                    "memories are saved to your account dashboard. "
                    "As a guest I don't store anything between visits."
                )
        if user is not None and self.db is not None:
            try:
                saved = self._saved_context(
                    user, question, chat_id=chat_id,
                    retriever=retriever, upload_sources=upload_sources)
            except DbError as exc:
                return None, self._db_error_response(exc)
            if memory_saved and memory_saved not in saved["memory_used"]:
                saved["memory_used"] = [memory_saved] + saved["memory_used"]
            if direct_answer is None and model_id not in (
                        CODEMIND_ID, VISIONMIND_ID, RESEARCHMIND_ID,
                        DEEPSEEK_ID) \
                    and route.intent != "research":
                lowered = question.lower()
                if any(phrase in lowered for phrase in _RECALL_PHRASES):
                    relevant = saved["memory_used"] or saved["all_memories"][:5]
                    if relevant:
                        direct_answer = (
                            "From your saved memory:\n"
                            + "\n".join(f"- {text}" for text in relevant)
                        )
                        saved["memory_used"] = relevant
                    else:
                        direct_answer = (
                            "You haven't saved any memories yet. Tell me "
                            "\"remember that ...\" and I'll keep it in "
                            "your dashboard."
                        )
        if visionmind_redirect and direct_answer is None:
            direct_answer = (
                "I'm VisionMind-1B, I only generate images — "
                "describe the picture you want (for example: "
                "\"the Taj Mahal at sunrise\"), or switch to "
                "WiseNtry-1B for questions and CodeMind-1B for coding."
            )
        return {
            "model": active_agent,
            "agent_mode": model_id,
            "active_agent": active_agent,
            "auto_switched": auto_switched,
            "question": question,
            "top_k": top_k,
            "session_id": session_id,
            "history": clean_history,
            "uploads": uploads,
            "retriever": retriever,
            "source": source,
            "allowed_sources": allowed_sources,
            "threshold": threshold,
            "retrieval_query": retrieval_query,
            "want_images": want_images,
            "speed": ("instant" if payload.get("speed") == "instant"
                      else "auto"),
            "route": route,
            "auto_routed": auto_routed,
            "image_query": route.image_query or question,
            "user": user,
            "chat_id": chat_id,
            "chat": chat,
            "context": saved["context"],
            "memory_used": saved["memory_used"],
            "context_used": saved["context_used"],
            "memory_saved": memory_saved,
            "direct_answer": direct_answer,
            "privacy_mode": privacy_mode,
            "reply_language": route.language,
            "reply_language_script": route.language_script,
            "decision_confidence": decision_confidence,
            "decision_source": decision_source,
            "research_sources": [],
            "research_engine": None,
        }, None

    def _cache_key(self, prep: dict) -> str:
        raw = json.dumps({
            "q": prep["question"].lower(),
            "rq": prep["retrieval_query"].lower(),
            "top_k": prep["top_k"],
            "source": prep["source"],
            "allowed": sorted(prep["allowed_sources"] or []),
            "uploads": [(d["source"], d["chunks"], d["characters"]) for d in prep["uploads"]],
            "session": prep["session_id"] if prep["uploads"] else None,
            "ai_configured": env_llm_config() is not None,
            "images": prep["want_images"],
            "intent": prep["route"].intent,
            "agent_mode": prep["agent_mode"],
            "perplexity": perplexity_config() is not None,
            "decider": decider_enabled(),
            "reply_language": prep.get("reply_language"),
        }, sort_keys=True)
        return hashlib.sha1(raw.encode()).hexdigest()

    def _public_citations(self, prep: dict, citations: list) -> list:
        """Citations users may see (v8 backend hidden).

        User documents keep their clean title; web research sources
        keep title+URL; built-in evidence is generic "Source
        checked" with no filename/dataset/row/chunk identifiers.
        """
        upload_sources = {d.get("source") for d in prep.get("uploads") or []}
        public = []
        for citation in citations or []:
            source = citation.get("source") or ""
            if str(citation.get("url") or "").startswith("http"):
                public.append({
                    "number": citation.get("number"),
                    "source": "Source checked",
                    "title": citation.get("title")
                    or citation.get("heading") or "Web source",
                    "url": citation.get("url"),
                    "heading": "",
                    "kind": "web",
                })
            elif source in upload_sources and source.lower().endswith((".md",".txt",".pdf",".docx",".csv",".json",".jsonl")):
                public.append({
                    "number": citation.get("number"),
                    "source": source,
                    "title": source,
                    "heading": citation.get("heading") or "",
                    "kind": "user_document",
                })
            else:
                public.append({
                    "number": citation.get("number"),
                    "source": "Source checked",
                    "title": "Source checked",
                    "heading": "",
                    "kind": "checked",
                })
        return public

    def _body_from_answer(self, prep: dict, answer, images: list) -> dict:
        data = answer.to_dict()
        body = data["answer"].split("\n\nSources:")[0].strip()
        route = prep["route"]
        citations = self._public_citations(prep, data["citations"])
        # Research web citations join the citation list (numbered
        # after document citations) and travel separately too.
        research_sources = prep.get("research_sources") \
            or data.get("online_sources") or []
        seen_urls = {c.get("url") for c in citations if c.get("url")}
        for item in research_sources:
            if item.get("url") and item.get("url") in seen_urls:
                continue
            citations.append({
                "number": len(citations) + 1,
                "source": "Source checked",
                "title": item.get("title") or "Web source",
                "url": item.get("url"),
                "heading": "",
                "kind": "web",
            })
        sources_used = []
        for label in data.get("sources_used") or []:
            clean = label if label in ("Sources checked",
                                       "Your documents",
                                       "Online sources") \
                else "Sources checked"
            if clean not in sources_used:
                sources_used.append(clean)
        if citations and not sources_used:
            sources_used = ["Sources checked"]
        # Smart improvised follow-ups after every reply: AI when an
        # AI/research answer was already generated, else contextual
        # templates.  Document-only/abstain paths never make a
        # surprise extra AI call.
        # v15.9 speed: no extra AI call for follow-up chips;
        # deterministic contextual suggestions only.
        suggestions = None
        if not suggestions:
            suggestions = smart_suggestions(
                prep["question"], body, intent=route.intent,
                language=prep.get("reply_language") or route.language,
                active_agent=prep["active_agent"],
                language_script=prep.get("reply_language_script"))
        truth = truth_score(
            mode=data["mode"], confidence=data["confidence"],
            citations=citations, abstained=data["abstained"],
            answer=body, sources_used=sources_used,
            verification=data.get("verification"))
        # Decision Engine: Truth Score scoring + answer/abstain.
        # Only the blended score and a small confidence percentage
        # reach users; probabilities/slugs stay server-side.
        decision_confidence = prep.get("decision_confidence")
        abstain_recommended = bool(data["abstained"])
        if decider_enabled() and route.intent not in (
                "greeting", "thanks", "help", "image_generate"):
            try:
                result = decide(
                    f"Question: {prep['question'][:1200]}\n"
                    f"Answer: {body[:2500]}\n"
                    f"Mode: {data['mode']}; citations: "
                    f"{len(citations)}; confidence: "
                    f"{data['confidence']}",
                    [
                        {"id": "should_abstain", "type": "noul",
                         "options": ["yes", "no", "uncertain"],
                         "instructions": "Should the assistant "
                                         "abstain instead of giving "
                                         "this answer?",
                         "criteria": {
                             "true": "Evidence is insufficient; "
                                     "abstaining is safer.",
                             "false": "Answer is sufficiently "
                                      "supported; safe to answer."}},
                    ],
                )
                answers = result["answers"]
                # v14: Decider never mints a truth percentage; it
                # may only recommend abstention / routing caution.
                truth["method"] += " + Decider abstention check"
                abstain = answers.get("should_abstain") or {}
                if abstain.get("noul") == "yes" and \
                        (abstain.get("confidence") or 0) >= 0.75:
                    abstain_recommended = True
                confidences = [
                    a.get("confidence") for a in answers.values()
                    if a.get("confidence") is not None]
                if confidences:
                    decision_confidence = round(
                        sum(confidences) / len(confidences), 4)
            except DeciderError:
                pass  # heuristic Truth Score + local router remain
        # Retrieved chunks are backend internals: expose only the
        # user's own document passages, never corpus/dataset chunks,
        # scores or matched terms.
        upload_sources = {d.get("source") for d in prep.get("uploads") or []}
        public_chunks = [{
            "source": chunk.get("source"),
            "heading": chunk.get("heading") or "",
            "text": chunk.get("text") or "",
        } for chunk in data["retrieved"]
            if chunk.get("source") in upload_sources]
        public_uploads = [{
            "source": d.get("source"),
            "title": d.get("title") or d.get("source"),
            "characters": d.get("characters"),
        } for d in prep.get("uploads") or []]
        panel = trust_panel(
            truth, decision_confidence=decision_confidence,
            memory_used=prep.get("memory_used") or [],
            abstain_recommended=abstain_recommended,
            active_agent=prep["active_agent"],
            decision_source=prep.get("decision_source")
            or "local-router")
        memory_used = prep.get("memory_used") or []
        context_used = prep.get("context_used") or {}
        personalization = None
        if memory_used or context_used.get("documents") or \
                context_used.get("past_messages"):
            personalization = {
                "banner": "Personalised from your memory"
                          + (f" ({len(memory_used)} remembered)"
                             if memory_used else "")
                          + " — manage it in Settings.",
                "memory_count": len(memory_used),
                "documents_used": int(
                    context_used.get("documents") or 0),
                "past_messages_used": int(
                    context_used.get("past_messages") or 0),
            }
        return {
            # Prep routing is authoritative for the agent identity
            # (Answer defaults to WiseNtry-1B).
            "model": prep["active_agent"],
            "active_agent": prep["active_agent"],
            "agent_mode": prep["agent_mode"],
            "auto_switched": bool(prep["auto_switched"]),
            "question": prep["question"],
            "answer": body,
            "answer_full": body,
            "citations": citations,
            "confidence": data["confidence"],
            "abstained": data["abstained"],
            "mode": data["mode"],
            "llm_error": data["llm_error"],
            "ai_error": data.get("ai_error"),
            "ai_error_detail": data.get("ai_error_detail"),
            "route": data.get("route"),
            "sources_used": sources_used,
            "label": data.get("label"),
            "suggestions": suggestions,
            "chunks": public_chunks,
            "uploads": public_uploads,
            "images": images,
            # v6 fields (always present so the UI can rely on them).
            "chat_id": prep.get("chat_id"),
            "memory_used": prep.get("memory_used") or [],
            "memory_count": len(prep.get("memory_used") or []),
            "memory_saved": prep.get("memory_saved"),
            "context_used": prep.get("context_used") or {},
            "generated_images": prep.get("generated_images") or [],
            "image_generation": _public_image_status(
                prep.get("image_generation")),
            "truth_score": truth,
            "privacy_mode": bool(prep.get("privacy_mode")),
            "reply_language": prep.get("reply_language"),
            # v8: small Decision confidence only (0-1); research
            # engine/sources are user-relevant, backend datasets not.
            "decision_confidence": decision_confidence,
            "abstain_recommended": abstain_recommended,
            "research_sources": normalize_research_sources(research_sources),
            "online_sources": normalize_research_sources(research_sources),
            "research_source_count": len(normalize_research_sources(research_sources)),
            "research_plan": research_plan(prep["question"])
                if data["mode"] == "research" or research_sources else None,
            "research_engine": prep.get("research_engine"),
            # v9: combined Trust Panel + personalization banner.
            "trust_panel": panel,
            "verification": data.get("verification"),
            "language_analysis": data.get("language_analysis"),
            "correction": bool(data.get("correction")),
            "self_corrected": bool(data.get("self_corrected")),
            "knowledge_mode": route.knowledge_mode,
            "personalization": personalization,
        }

    def _widen_if_needed(self, prep: dict) -> None:
        """Auto-routing safety net.

        When the router narrowed the search to topic sources but
        that subset cannot answer confidently, widen to the full
        corpus before answering — routing must never hide an answer
        that exists elsewhere. Cheap: the index is in memory.
        """
        if not prep["auto_routed"]:
            return
        if prep["route"].intent in ("greeting", "thanks", "help",
                                    "coding", "conversation", "creative",
                                    "image_generate", "research"):
            return
        results = prep["retriever"].search(
            prep["retrieval_query"], top_k=prep["top_k"],
            source=prep["source"], allowed_sources=prep["allowed_sources"],
        )
        confidence = confidence_score(prep["retrieval_query"], results)
        if not results or confidence < prep["threshold"]:
            prep["allowed_sources"] = None
            prep["auto_routed"] = False


    # -- v7 tools ----------------------------------------------------

    def _resolve_doc_text(self, user, payload, text_field="text"):
        """(title, text, error) from pasted text, a saved document
        id, a built-in source name, or the session uploads."""
        if not isinstance(payload, dict):
            return None, None, (400, {
                "error": "Request body must be a JSON object."})
        text = payload.get(text_field)
        if isinstance(text, str) and text.strip():
            return str(payload.get("title") or "Document")[:120], \
                text[:200_000], None
        document_id = payload.get("document_id")
        if document_id is not None:
            if user is None or self.db is None:
                return None, None, (401, {
                    "error": "Sign in to use saved documents.",
                    "code": "auth_required"})
            try:
                docs = self.db.list_documents(
                    user["id"], include_text=True)
            except DbError as exc:
                return None, None, self._db_error_response(exc)
            for doc in docs:
                if str(doc["id"]) == str(document_id):
                    return doc.get("filename") or "Document", \
                        doc.get("text") or "", None
            return None, None, (404, {"error": "Document not found."})
        # v10: built-in corpus files are never extractable via
        # tools — only the user's own text/documents.
        return None, None, (400, {
            "error": "Provide 'text' or 'document_id'."})


    # -- v15.2: 166-tool backend registry -------------------------

    # -- enterprise ---------------------------------------------------
    def _ent(self):
        if self.enterprise is None:
            return None, (503, {"error": "Enterprise store unavailable."})
        return self.enterprise, None

    def ent_create_key(self, user, payload):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        payload = payload if isinstance(payload, dict) else {}
        row, error = ent.create_key(user["id"], payload.get("name"),
                                    payload.get("scopes"))
        return (400, {"error": error}) if error else (201, row)

    def ent_list_keys(self, user):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        return 200, {"keys": ent.list_keys(user["id"])}

    def ent_revoke_key(self, user, key_id):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        return ((200, {"ok": True}) if ent.revoke_key(user["id"], key_id)
                else (404, {"error": "Key not found."}))

    def ent_create_kb(self, user, payload):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        payload = payload if isinstance(payload, dict) else {}
        row, error = ent.create_kb(user["id"], payload.get("name"),
                                   payload.get("description", ""))
        return (400, {"error": error}) if error else (201, row)

    def ent_list_kbs(self, user):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        return 200, {"knowledge_bases": ent.list_kbs(user["id"])}

    def ent_delete_kb(self, user, kb_id):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        return ((200, {"ok": True}) if ent.delete_kb(user["id"], kb_id)
                else (404, {"error": "Knowledge base not found."}))

    def ent_add_documents(self, user, kb_id, payload, api_key=None):
        ent, err = self._ent()
        if err: return err
        owner = api_key["owner"] if api_key else (user or {}).get("id")
        if owner is None: return 401, {"error": "Sign in required."}
        payload = payload if isinstance(payload, dict) else {}
        docs = payload.get("documents") or [payload]
        if not isinstance(docs, list) or len(docs) > 100:
            return 400, {"error": "documents must be a list of <=100."}
        added = []
        for doc in docs:
            if not isinstance(doc, dict):
                return 400, {"error": "Each document must be an object."}
            row, error = ent.add_document(
                owner, kb_id, doc.get("title"), doc.get("text"),
                doc.get("source", ""))
            if error:
                return (404 if "not found" in error else 400), {"error": error}
            added.append(row)
        return 201, {"documents": added}

    def ent_list_documents(self, user, kb_id):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        docs = ent.list_documents(user["id"], kb_id)
        return ((404, {"error": "Knowledge base not found."})
                if docs is None else (200, {"documents": docs}))

    def ent_create_webhook(self, user, payload):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        payload = payload if isinstance(payload, dict) else {}
        row, error = ent.create_webhook(user["id"], payload.get("url"),
                                        payload.get("events"))
        return (400, {"error": error}) if error else (201, row)

    def ent_list_webhooks(self, user):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        return 200, {"webhooks": ent.list_webhooks(user["id"])}

    def ent_delete_webhook(self, user, webhook_id):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        return ((200, {"ok": True})
                if ent.delete_webhook(user["id"], webhook_id)
                else (404, {"error": "Webhook not found."}))

    def ent_analytics(self, user):
        ent, err = self._ent()
        if err: return err
        if user is None: return 401, {"error": "Sign in required."}
        return 200, ent.analytics(user["id"],
                                  admin=enterprise_is_admin(user))

    def v1(self, raw_key, scope, payload):
        """Public API: Bearer key, scope-checked, cited answers."""
        ent, err = self._ent()
        if err: return err
        started = time.time()
        key, status = ent.authenticate(raw_key, scope)
        if key is None:
            return status, {"error": "Invalid API key."
                            if status == 401 else
                            f"API key lacks the {scope} scope."}
        payload = payload if isinstance(payload, dict) else {}
        kb_id = str(payload.get("kb_id") or "")
        query = str(payload.get("question") or payload.get("query")
                    or "")[:8000]
        if not kb_id or not query.strip():
            return 400, {"error": "kb_id and question are required."}
        if scope == "search":
            hits, error = ent.search(key["owner"], kb_id, query,
                                     payload.get("top_k", 5))
            body = {"results": hits}
        else:
            body, error = ent.ask(key["owner"], kb_id, query,
                                  payload.get("top_k", 5))
        latency = (time.time() - started) * 1000
        ent.record(key["owner"], f"api.{scope}", kb_id,
                   404 if error else 200, latency)
        if error:
            return 404, {"error": error}
        ent.emit(key["owner"], f"api.{scope}",
                 {"kb_id": kb_id, "grounded": body.get("grounded")})
        return 200, body

    def tools_catalog(self):
        return 200, tool_catalog()

    def tools_route(self, user, payload):
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        prompt = payload.get("prompt") or payload.get("question")
        if not isinstance(prompt, str) or not prompt.strip():
            return 400, {"error": "Field 'prompt' is required."}
        filenames = payload.get("filenames") or []
        if not isinstance(filenames, list):
            return 400, {"error": "Field 'filenames' must be a list."}
        route = route_prompt(prompt, [str(x)[:200] for x in filenames[:10]])
        return 200, {"route": route, "tool": route}

    def tools_run(self, user, payload):
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        try:
            result = run_tool(payload)
        except ToolError as exc:
            return exc.status, {"error": str(exc), "code": exc.code}
        return 200, {"result": result}

    def image_edit(self, user, payload):
        """Image Studio pixel edits: resize aspect, erase,
        plain-background removal, rotate, flip (rag/image_edit.py).
        Deterministic Pillow work, labelled edited, never generated.
        """
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        try:
            return 200, edit_image(payload)
        except ImageEditError as exc:
            return exc.status, {"error": str(exc)}

    # -- v15.4 server-side task orchestration ----------------------
    def _task_session_key(self, prep_or_user, payload=None):
        user = prep_or_user.get("user") if isinstance(
            prep_or_user, dict) else prep_or_user
        if user is not None:
            return f"user:{user['id']}"
        session_id = None
        if isinstance(prep_or_user, dict):
            session_id = prep_or_user.get("session_id")
        if not session_id and isinstance(payload, dict):
            session_id = payload.get("session_id")
        if session_id and valid_session_id(session_id):
            return f"session:{session_id}"
        return None

    def _task_body(self, prep, task, text, result=None):
        answer = Answer(
            question=prep["question"], text=text, confidence=0.95,
            abstained=False, mode="task",
            route=prep["route"].to_dict(),
            label="WiseNtry task — server-side, with your confirmation")
        body = self._body_from_answer(prep, answer, [])
        body["task"] = task.public()
        body["tool_route"] = task.route
        if result is not None:
            body["tool_result"] = result
            body["download"] = result.get("file")
        body["suggestions"] = []
        return body

    @staticmethod
    def _clean_task_files(files):
        cleaned = []
        if not isinstance(files, list):
            return cleaned
        for item in files[:10]:
            if not isinstance(item, dict):
                continue
            name = safe_filename(str(item.get("filename") or "file"))
            data = item.get("content_base64") or ""
            if isinstance(data, str) and data:
                cleaned.append({"filename": name,
                                "content_base64": data})
        return cleaned

    def _attach_to_task(self, task, payload):
        files = self._clean_task_files(
            payload.get("tool_files") or payload.get("files") or [])
        if files:
            task.files = (task.files + files)[:10]
        ocr_text = payload.get("ocr_text")
        if isinstance(ocr_text, str) and ocr_text.strip():
            task.ocr_text = (task.ocr_text + "\n\n" + ocr_text)[:500_000]
        text = payload.get("tool_text") or payload.get("text")
        if isinstance(text, str) and text.strip():
            task.text = text[:500_000]
        if isinstance(payload.get("tool_params"), dict):
            task.params.update(payload["tool_params"])
        if task.ready():
            task.state = "awaiting_confirmation"
        return task

    def _run_confirmed_task(self, prep, task):
        try:
            result = execute_task(task)
        except ToolError as exc:
            self.tasks.finish(task, "failed")
            return self._task_body(
                prep, task,
                f"I could not finish that: {exc} "
                "Please check the file and ask again — nothing "
                "was faked.",
                {"ok": False, "error": str(exc), "code": exc.code,
                 "file": None, "tool": {"id": task.tool_id}})
        self.tasks.finish(task, "done")
        text = done_message(task, result)
        if result.get("text") and task.tool_id == "ocr_extract":
            text += "\n\n" + result["text"]
        elif result.get("text"):
            text += "\n\n" + result["text"]
        if result.get("file"):
            text += (f"\n\nDownload ready: "
                     f"{result['file']['filename']} "
                     f"({result['file']['size']} bytes).")
        if result.get("warnings"):
            text += "\n\nWarnings: " + "; ".join(result["warnings"])
        return self._task_body(prep, task, text, result)

    def _task_body_for_ask(self, prep, payload):
        """Friendly ask -> files -> confirm -> execute, in chat.

        Returns a complete ask body, or None when the prompt is
        not a file/output task (ordinary chat / instant tools).
        An explicit tool_id (Tools panel) bypasses orchestration:
        the user already chose the tool and inputs there.
        """
        if payload.get("tool_id"):
            return None
        question = prep["question"]
        session_key = self._task_session_key(prep, payload)
        if session_key is None:
            return None
        task = self.tasks.active(session_key)
        if task is not None:
            if is_no(question):
                self.tasks.finish(task, "cancelled")
                return self._task_body(prep, task,
                                       cancelled_message(task))
            if task.state == "awaiting_confirmation" and is_yes(question):
                return self._run_confirmed_task(prep, task)
            # Files/text arriving with this message attach to the
            # pending task instead of starting a new chat answer.
            had_input = bool(
                payload.get("tool_files") or payload.get("files")
                or payload.get("ocr_text") or payload.get("tool_text"))
            if had_input:
                self._attach_to_task(task, payload)
                if task.ready():
                    return self._task_body(
                        prep, task, task.confirm_message())
                return self._task_body(prep, task, task.ask_message())
            if task.state == "awaiting_files" and task.needs_text():
                task.text = question[:500_000]
                task.state = "awaiting_confirmation"
                return self._task_body(prep, task,
                                       task.confirm_message())
            if task.state == "awaiting_files" and not detect_task(question):
                # A caption/title for the pending task (any language).
                task.text = (task.text + "\n" + question).strip()[:500_000]
                return self._task_body(prep, task, task.ask_message())
            # A brand-new task prompt replaces the pending one.
            if detect_task(question):
                self.tasks.finish(task, "cancelled")
                task = None
            else:
                return self._task_body(
                    prep, task,
                    task.confirm_message()
                    if task.state == "awaiting_confirmation"
                    else task.ask_message())
        route = detect_task(question)
        if route is None:
            return None
        # Text after a colon is the input for text tools.
        language = prep.get("reply_language") or None
        task = self.tasks.create(
            session_key, route, question, language=language,
            script=prep.get("reply_language_script"))
        if task.needs_text() and ":" in question:
            task.text = question.split(":", 1)[1].strip()
        self._attach_to_task(task, payload)
        if task.ready():
            task.state = "awaiting_confirmation"
            return self._task_body(prep, task, task.confirm_message())
        task.state = "awaiting_files"
        return self._task_body(prep, task, task.ask_message())

    def task_files(self, user, payload):
        """Attach files/OCR text to a pending task -> confirm ask."""
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        session_key = self._task_session_key(user, payload)
        if session_key is None:
            return 400, {"error": "Field 'session_id' is required."}
        task = self.tasks.get(str(payload.get("task_id") or ""),
                              session_key) \
            or self.tasks.active(session_key)
        if task is None or task.state not in (
                "awaiting_files", "awaiting_confirmation"):
            return 404, {"error": "No pending task. Ask in chat "
                                  "first, then send the files.",
                         "code": "task_not_found"}
        self._attach_to_task(task, payload)
        if task.ready():
            task.state = "awaiting_confirmation"
            answer = task.confirm_message()
        else:
            answer = task.ask_message()
        return 200, {"answer": answer, "task": task.public(),
                     "mode": "task", "download": None,
                     "suggestions": []}

    def task_confirm(self, user, payload):
        """Confirm (execute on server) or cancel a pending task."""
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        session_key = self._task_session_key(user, payload)
        if session_key is None:
            return 400, {"error": "Field 'session_id' is required."}
        task = self.tasks.get(str(payload.get("task_id") or ""),
                              session_key) \
            or self.tasks.active(session_key)
        if task is None or task.state not in (
                "awaiting_files", "awaiting_confirmation"):
            return 404, {"error": "No pending task to confirm.",
                         "code": "task_not_found"}
        if payload.get("confirm") is False or payload.get(
                "action") == "cancel":
            self.tasks.finish(task, "cancelled")
            return 200, {"answer": cancelled_message(task),
                         "task": task.public(), "mode": "task",
                         "download": None, "suggestions": []}
        if not task.ready():
            return 200, {"answer": task.ask_message(),
                         "task": task.public(), "mode": "task",
                         "download": None, "suggestions": []}
        # Minimal prep for the shared answer-body builder.
        from .router import classify
        prep = {"question": task.prompt, "route": classify(task.prompt),
                "reply_language": task.language, "uploads": [],
                "active_agent": "WiseNtry-1B", "agent_mode": "auto",
                "auto_switched": False, "auto_routed": False,
                "user": user, "chat_id": None,
                "session_id": payload.get("session_id")}
        body = self._run_confirmed_task(prep, task)
        return 200, body

    def _tool_body_for_ask(self, prep, payload):
        """Run an explicit backend-tool prompt inside chat.

        File/output tasks go through the friendly server-side
        task flow (ask for files, confirm, execute, download).
        Instant tools (calculator family) and explicit Tools-panel
        runs execute immediately.  Returns None for ordinary chat.
        """
        if not isinstance(payload, dict):
            return None
        task_body = self._task_body_for_ask(prep, payload)
        if task_body is not None:
            return task_body
        question = prep["question"]
        files = payload.get("tool_files") or payload.get("files") or []
        filenames = []
        if isinstance(files, list):
            filenames = [str(f.get("filename") or "")[:200]
                         for f in files if isinstance(f, dict)]
        if not filenames:
            filenames = [str(d.get("source") or "")
                         for d in prep.get("uploads") or []]
        explicit = payload.get("tool_id")
        # Backend-only specialist routing (hidden registry):
        # planned specialist predictions abstain honestly instead
        # of a general-model guess; ready handlers run below via
        # the normal tool path; model-handled topics fall through.
        if not explicit:
            specialist = route_specialist(question, filenames)
            if specialist and specialist["action"] == "abstain":
                answer = Answer(
                    question=question,
                    text=abstain_message(specialist),
                    confidence=specialist["confidence"],
                    abstained=True, mode="specialist_abstain",
                    route=prep["route"].to_dict(),
                    label="Specialist check not available yet")
                body = self._body_from_answer(prep, answer, [])
                body["specialist"] = public_view(specialist)
                return body
            if specialist and specialist["action"] == "run" and (
                    files or payload.get("tool_text")
                    or payload.get("text") or prep.get("uploads")):
                explicit = specialist["backend_tool"]
                prep["specialist"] = public_view(specialist)
        route = None
        if isinstance(explicit, str) and explicit:
            route = {"tool_id": explicit, "params": {},
                     "confidence": 1.0, "reason": "explicit tool_id"}
        else:
            route = route_prompt(question, filenames)
        if not route:
            return None
        params = dict(route.get("params") or {})
        if isinstance(payload.get("tool_params"), dict):
            params.update(payload["tool_params"])
        text = payload.get("tool_text") or payload.get("text") or ""
        if not text and ":" in question:
            text = question.split(":", 1)[1].strip()
        if not text and prep.get("uploads"):
            text = "\n\n".join(str(d.get("text") or "")
                                 for d in prep["uploads"])[:200_000]
        tool_payload = {
            "tool_id": route["tool_id"], "prompt": question,
            "text": text if isinstance(text, str) else "",
            "secondary_text": payload.get("secondary_text") or "",
            "files": files if isinstance(files, list) else [],
            "params": params,
        }
        try:
            result = run_tool(tool_payload)
            answer_text = result.get("text") or "Tool completed."
            if result.get("file"):
                answer_text += (
                    f"\n\nDownload ready: {result['file']['filename']} "
                    f"({result['file']['size']} bytes). Use the "
                    "download button below.")
            if result.get("warnings"):
                answer_text += "\n\nWarnings: " + "; ".join(
                    result["warnings"])
        except ToolError as exc:
            result = {"ok": False, "error": str(exc),
                      "code": exc.code, "file": None,
                      "tool": {"id": route["tool_id"]}}
            answer_text = (
                f"I selected the {route.get('tool_name') or route['tool_id']} "
                f"backend tool, but it needs more input: {exc} "
                "Open Tools, choose that tool, add the file or text, "
                "then run it. I have not created a fake result.")
        answer = Answer(
            question=question, text=answer_text,
            confidence=float(route.get("confidence") or 0.9),
            abstained=False, mode="tool",
            route=prep["route"].to_dict(),
            label="Backend tool — deterministic result")
        body = self._body_from_answer(prep, answer, [])
        body["tool_route"] = route
        if prep.get("specialist"):
            body["specialist"] = prep["specialist"]
        body["tool_result"] = result
        body["download"] = result.get("file")
        body["suggestions"] = [
            "Open Tools", "Run another tool",
            "Explain this result"]
        return body

    def xray(self, user, payload):
        title, text, error = self._resolve_doc_text(user, payload)
        if error:
            return error
        return 200, {"xray": document_xray(title, text)}

    def cv_match(self, user, payload):
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        job = payload.get("job_text")
        if not isinstance(job, str) or not job.strip():
            return 400, {"error": "Field 'job_text' is required."}
        title, cv_text, error = self._resolve_doc_text(
            user, payload, text_field="cv_text")
        if error:
            return error
        result = cv_job_match(cv_text, job[:50_000])
        result["cv_title"] = title
        return 200, {"match": result}

    def exam(self, user, payload):
        title, text, error = self._resolve_doc_text(user, payload)
        if error:
            return error
        return 200, {"exam": exam_cards(title, text)}

    def doc_compare(self, user, payload):
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        a, b = payload.get("text_a"), payload.get("text_b")
        if not isinstance(a, str) or not a.strip() or not isinstance(b, str) or not b.strip():
            return 400, {"error": "Fields 'text_a' and 'text_b' are required."}
        result = compare_documents(a[:200_000], b[:200_000])
        result["similarity_pct"] = round(100 * result.get("similarity", 0), 1)
        result["changed_values"] = (
            [f"number added: {v}" for v in result["numbers"]["added"]] +
            [f"number removed: {v}" for v in result["numbers"]["removed"]] +
            [f"date added: {v}" for v in result["dates"]["added"]] +
            [f"date removed: {v}" for v in result["dates"]["removed"]])
        return 200, {"compare": result}

    def extract_fields_tool(self, user, payload):
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return 400, {"error": "Field 'text' is required."}
        return 200, {"fields": extract_fields(text[:200_000])}

    def table_analyze(self, user, payload):
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return 400, {"error": "Field 'text' is required."}
        return 200, {"table": analyze_table(text[:200_000])}

    def research_sources(self, user, payload):
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            return 400, {"error": "Field 'question' is required."}
        language = payload.get("language") or "en"
        if language not in ("en", "hi", "te", "de"):
            language = "en"
        sources = search_sources(question.strip()[:300], limit=6,
                                 timeout=8.0, language=language)
        for i, src in enumerate(sources, 1):
            src["number"] = i
        return 200, {"sources": sources,
                     "method": "Wikipedia API citations; empty means lookup found nothing, never invented"}

    def voice_session(self, user, payload):
        """POST /api/voice/session: mint ephemeral voice token.

        The provider API key stays server-side (VOICE_API_KEY);
        the browser receives only a short-lived token plus an
        encoded WebSocket URL/setup. Rate-limited per IP.
        """
        return voice_session(user, payload)

    def advanced(self, user, path, payload):
        """POST /api/advanced/* — workflows, memory, computer-use
        safety, live translation, offline mini, WhatsApp, eval."""
        payload = payload if isinstance(payload, dict) else {}
        try:
            if path == "/api/advanced/workflow/plan":
                return 200, plan_workflow(
                    payload.get("goal"),
                    parallel=bool(payload.get("parallel")))
            if path == "/api/advanced/workflow/run":
                return 200, run_workflow(payload)
            if path == "/api/advanced/memory/extract":
                return 200, extract_memories(payload.get("text"))
            if path == "/api/advanced/memory/recall":
                return 200, recall_memories(
                    str(payload.get("query") or ""),
                    payload.get("memories") or [],
                    limit=int(payload.get("limit") or 5))
            if path == "/api/advanced/computer-use/check":
                return 200, check_computer_action(payload)
            if path == "/api/advanced/translate":
                return 200, translate_chunk(payload)
            if path == "/api/advanced/offline/manifest":
                return 200, offline_manifest(payload)
            if path == "/api/advanced/offline/sync":
                return 200, resolve_sync(payload.get("local") or [],
                                         payload.get("remote") or [])
            if path == "/api/advanced/whatsapp/reply":
                return 200, whatsapp_reply(payload)
            if path == "/api/advanced/eval/run":
                return 200, run_eval(payload.get("cases") or [],
                                     payload.get("answers") or {},
                                     payload.get("baseline"))
        except (ValueError, TypeError) as exc:
            return 400, {"error": str(exc)}
        return 404, {"error": f"Not found: {path}"}

    def image_generate(self, user, payload):
        """Image Studio: style/size/count generation, honest fallback.

        POST /api/image-generate {prompt, style, size, count, seed,
        mode: create|variation|edit, edit_instruction}. Generated
        images carry provider/model; on any provider failure the
        response is retrieved pictures labelled generated:False —
        never presented as AI-generated.
        """
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        prompt = payload.get("prompt")
        prompt = prompt.strip() if isinstance(prompt, str) else ""
        if not prompt:
            return 400, {"error": "Provide a 'prompt' describing the image."}
        if len(prompt) > 1000:
            return 400, {"error": "Prompt is too long (max 1000 characters)."}
        try:
            count = int(payload.get("count") or 1)
            seed = int(payload.get("seed") or 0)
        except (TypeError, ValueError):
            return 400, {"error": "'count' and 'seed' must be numbers."}
        options = {
            "style": str(payload.get("style") or "natural"),
            "size_id": str(payload.get("size") or "square"),
            "seed": seed,
            "mode": str(payload.get("mode") or "create"),
            "edit_instruction": str(
                payload.get("edit_instruction") or "")[:300],
        }
        try:
            result = generate_images(prompt, count=count, **options)
        except ImageGenError as exc:
            try:
                retrieved = search_images(prompt, limit=4, timeout=2.5)
            except Exception:
                retrieved = []
            retrieved = [{**img, "generated": False, "retrieved": True}
                         for img in retrieved]
            return 200, {
                "images": retrieved, "generated": False,
                "retrieved": bool(retrieved),
                "error_category": exc.category,
                "status": _public_image_status(),
                "options": image_options(),
                "message": (
                    "Image generation is not configured on this server "
                    "yet. Showing retrieved pictures instead — existing "
                    "photos, not AI-generated."
                    if exc.category == "not_configured" else
                    "Generation failed (" +
                    exc.category.replace("_", " ") +
                    "). Showing retrieved pictures instead — existing "
                    "photos, not AI-generated."),
            }
        return 200, {**result, "status": _public_image_status(),
                     "options": image_options()}

    def poster(self, user, payload):
        """Agent Team: WiseNtry-1B copy -> VisionMind-1B image."""
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        topic = payload.get("topic") if isinstance(payload.get("topic"), str) else ""
        topic = topic.strip()
        text = str(payload.get("text") or "")
        if not topic and not text.strip():
            return 400, {"error": "Provide 'topic' or 'text'."}
        copy = poster_copy(topic or "WiseNtry AI", text)
        image, image_error = None, None
        try:
            image = generate_image(copy["image_prompt"])
        except ImageGenError as exc:
            image_error = exc.category
        return 200, {"poster": {
            **copy, "image": image, "image_error": image_error,
            "agents": ["WiseNtry-1B", "VisionMind-1B"],
        }}

    # -- v9: Agent Team, Compare, Export ---------------------------

    def _agent_ask(self, user, payload, model_id, question):
        """One agent's answer body for Team/Compare (no chat save)."""
        body_payload = {
            "question": question,
            "model": model_id,
            "images": False,
            "session_id": payload.get("session_id"),
            "reply_language": payload.get("reply_language") or "auto",
            "privacy_mode": payload.get("privacy_mode") is True,
        }
        status, body = self.ask(body_payload, user)
        if status != 200:
            return {"agent": model_id, "status": "error",
                    "answer": body.get("error") or "Unavailable.",
                    "trust_panel": None, "mode": "error"}
        status_label = "done"
        if model_id == VISIONMIND_ID and \
                not (body.get("generated_images") or []):
            status_label = "fallback"
        return {
            "agent": body.get("active_agent") or model_id,
            "status": status_label,
            "answer": body.get("answer") or "",
            "mode": body.get("mode"),
            "abstained": bool(body.get("abstained")),
            "citations": body.get("citations") or [],
            "trust_panel": body.get("trust_panel"),
            "truth_score": body.get("truth_score"),
            "suggestions": body.get("suggestions") or [],
            "generated_images": body.get("generated_images") or [],
            "reply_language": body.get("reply_language"),
        }

    def team(self, user, payload):
        """Agent Team: agents collaborate with visible steps.

        ResearchMind gathers evidence, WiseNtry synthesises,
        CodeMind adds implementation when the task is build/code
        shaped, VisionMind adds a visual when the task asks for
        one (otherwise the step is shown as skipped, honestly).
        """
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        _task = payload.get("task") or payload.get("question")
        task = _task.strip() if isinstance(_task, str) else ""
        if not task:
            return 400, {"error": "Field 'task' is required."}
        if len(task) > MAX_QUESTION_CHARS:
            return 400, {"error": "Task is too long."}
        lowered = task.lower()
        wants_code = bool(re.search(
            r"\b(code|coding|app|build|website|function|script|"
            r"program|api|python|javascript|sql|develop|software|"
            r"tool)\b", lowered))
        wants_visual = bool(re.search(
            r"\b(image|poster|picture|logo|design|visual|banner|"
            r"illustration|photo)\b", lowered))
        steps = []
        research = self._agent_ask(
            user, payload, RESEARCHMIND_ID,
            f"Research this task and report evidence, options and "
            f"risks: {task}")
        steps.append({"step": 1, "role": "Research evidence",
                      **research})
        synthesis_q = (
            f"Task: {task}\n\nResearch findings:\n"
            f"{research['answer'][:2500]}\n\n"
            "Give the final, practical answer/plan for the task, "
            "grounded in the findings above.")
        synthesis = self._agent_ask(
            user, payload, MODEL_ID, synthesis_q)
        steps.append({"step": 2, "role": "Synthesis",
                      **synthesis})
        if wants_code:
            code = self._agent_ask(
                user, payload, CODEMIND_ID,
                f"Write the implementation code for this task, "
                f"with brief explanation: {task}")
            steps.append({"step": 3, "role": "Implementation",
                          **code})
        else:
            steps.append({
                "step": 3, "role": "Implementation",
                "agent": CODEMIND_NAME, "status": "skipped",
                "answer": "No coding needed for this task — "
                          "CodeMind-1B standing by.",
                "trust_panel": None})
        if wants_visual:
            visual = self._agent_ask(
                user, payload, VISIONMIND_ID,
                f"Generate an image for this task: {task}")
            steps.append({"step": 4, "role": "Visual", **visual})
        else:
            steps.append({
                "step": 4, "role": "Visual",
                "agent": VISIONMIND_NAME, "status": "skipped",
                "answer": "No visual requested — ask for a poster "
                          "or image and VisionMind-1B joins in.",
                "trust_panel": None})
        scores = []  # v14: no fabricated truth scores to average
        return 200, {"team": {
            "task": task,
            "agents": [MODEL_NAME, CODEMIND_NAME, VISIONMIND_NAME,
                       RESEARCHMIND_NAME],
            "steps": steps,
            "final_answer": synthesis["answer"],
            "trust_panel": synthesis.get("trust_panel"),
            "average_truth_score": (
                round(sum(scores) / len(scores)) if scores else None),
        }}

    def compare(self, user, payload):
        """Same question, agents side by side (Compare mode)."""
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        question = payload.get("question")
        question = question.strip() if isinstance(question, str) else ""
        if not question:
            return 400, {"error": "Field 'question' is required."}
        if len(question) > MAX_QUESTION_CHARS:
            return 400, {"error": "Question is too long."}
        requested = payload.get("agents")
        if requested is None:
            requested = [MODEL_ID, RESEARCHMIND_ID]
        elif isinstance(requested, str):
            requested = [requested]
        elif not isinstance(requested, list):
            return 400, {"error": "Field 'agents' must be a list."}
        allowed = {MODEL_ID: MODEL_NAME, CODEMIND_ID: CODEMIND_NAME,
                   DEEPSEEK_ID: DEEPSEEK_NAME, GPT_OSS_ID: GPT_OSS_NAME,
                   VISIONMIND_ID: VISIONMIND_NAME,
                   RESEARCHMIND_ID: RESEARCHMIND_NAME}
        agents = []
        for item in requested:
            key = str(item).strip().lower()
            if key in allowed and key not in agents:
                agents.append(key)
        if not agents:
            return 400, {"error": "No valid agents requested."}
        results = [self._agent_ask(user, payload, agent_id, question)
                   for agent_id in agents[:4]]
        # Rank by evidence actually attached, then non-abstention.
        ranked = sorted(
            (r for r in results if r.get("trust_panel")),
            key=lambda r: (
                int(r["trust_panel"].get("citation_count") or 0),
                not r.get("abstained")), reverse=True)
        return 200, {"compare": {
            "question": question,
            "results": results,
            "best_trust_agent": (ranked[0]["agent"]
                                 if ranked else None),
        }}

    def feedback(self, user, payload):
        return record_feedback(payload, (user or {}).get("id"))

    def preference(self, user, payload):
        return record_preference(payload, (user or {}).get("id"))

    def feedback_export(self, user, payload):
        if not user:
            return 401, {"error": "Sign in to export your training data."}
        return 200, {"export": export_training(user.get("id"))}

    def export(self, user, payload):
        """Export one answer as Markdown / PDF / share card."""
        if not isinstance(payload, dict):
            return 400, {"error": "Request body must be a JSON object."}
        fmt = str(payload.get("format") or "markdown").strip().lower()
        if fmt not in ("markdown", "pdf", "share_card"):
            return 400, {"error": "Field 'format' must be "
                                  "markdown, pdf or share_card."}
        question = str(payload.get("question") or "").strip()[:500]
        answer = payload.get("answer")
        answer = answer.strip() if isinstance(answer, str) else ""
        if not answer:
            return 400, {"error": "Field 'answer' is required."}
        if len(answer) > 50_000:
            return 400, {"error": "Answer is too long to export."}
        agent = str(payload.get("agent") or MODEL_NAME)[:60]
        trust = payload.get("trust_panel") \
            if isinstance(payload.get("trust_panel"), dict) else None
        citations = payload.get("citations") \
            if isinstance(payload.get("citations"), list) else []
        slug = re.sub(r"[^a-z0-9]+", "-",
                      (question or "wisentry-answer").lower()
                      ).strip("-")[:48] or "wisentry-answer"
        if fmt == "markdown":
            return 200, {"export": {
                "format": fmt, "filename": f"{slug}.md",
                "mime": "text/markdown",
                "content": export_markdown(
                    question, answer, agent=agent, trust=trust,
                    citations=citations)}}
        if fmt == "share_card":
            return 200, {"export": {
                "format": fmt, "filename": f"{slug}.html",
                "mime": "text/html",
                "content": export_share_card(
                    question, answer, agent=agent, trust=trust)}}
        pdf = export_pdf(question, answer, agent=agent, trust=trust)
        return 200, {"export": {
            "format": fmt, "filename": f"{slug}.pdf",
            "mime": "application/pdf",
            "content_base64": base64.b64encode(pdf).decode()}}

    def timeline(self, user):
        """Memory Timeline: memories/chats/documents, chronological."""
        if user is None:
            return 200, {"events": [], "note":
                         "Sign in to see your memory timeline."}
        error = self._require_db()
        if error:
            return error
        try:
            memories = self.db.list_memories(user["id"])
            chats = self.db.list_chats(user["id"])
            documents = self.db.list_documents(user["id"])
        except DbError as exc:
            return self._db_error_response(exc)
        events = (
            [{"kind": "memory", "title": m["text"],
              "created_at": m.get("created_at")} for m in memories]
            + [{"kind": "chat",
                "title": c.get("title") or "New chat",
                "created_at": c.get("created_at")} for c in chats]
            + [{"kind": "document",
                "title": d.get("filename") or "Document",
                "created_at": d.get("created_at")} for d in documents]
        )
        events.sort(key=lambda e: str(e["created_at"] or ""),
                    reverse=True)
        return 200, {"events": events[:200]}

    def whatsapp_verify(self, query: dict):
        """Meta webhook verification (hub.challenge handshake)."""
        token = os.environ.get("WHATSAPP_VERIFY_TOKEN") or ""
        if not token:
            return 503, {"error": "WhatsApp webhook not configured "
                                  "(set WHATSAPP_VERIFY_TOKEN)."}
        if query.get("hub.mode") == "subscribe" and \
                hmac.compare_digest(
                    str(query.get("hub.verify_token") or ""), token):
            return 200, {"challenge": query.get("hub.challenge") or ""}
        return 403, {"error": "Verification failed."}

    def whatsapp_webhook(self, payload):
        """Receive WhatsApp messages (stub: parse + acknowledge).

        Sending replies needs WHATSAPP_ACCESS_TOKEN +
        WHATSAPP_PHONE_NUMBER_ID and a Meta app — documented in
        README, never claimed as connected until configured.
        """
        messages = parse_whatsapp_payload(payload)
        configured = bool(
            os.environ.get("WHATSAPP_ACCESS_TOKEN")
            and os.environ.get("WHATSAPP_PHONE_NUMBER_ID"))
        return 200, {
            "received": len(messages),
            "reply_configured": configured,
            "note": ("Reply sending configured." if configured else
                     "Stub: messages received; reply sending needs "
                     "Meta WhatsApp setup (see README)."),
        }

    def _persist_chat(self, prep: dict, answer_text: str) -> None:
        """Save user+assistant messages when a chat_id was passed.

        Best-effort: a DB hiccup while saving must not lose the
        answer the user is already looking at.
        """
        user = prep.get("user")
        chat_id = prep.get("chat_id")
        if user is None or chat_id is None or self.db is None:
            return
        try:
            self.add_message(user, chat_id, "user", prep["question"])
            self.add_message(user, chat_id, "assistant", answer_text)
            chat = prep.get("chat") or {}
            title = None
            if (chat.get("title") or "New chat") == "New chat":
                title = prep["question"][:MAX_TITLE_CHARS]
            self.db.update_chat(user["id"], chat_id, title=title)
        except DbError:
            pass

    def _direct_answer(self, prep: dict) -> Answer:
        return Answer(
            question=prep["question"], text=prep["direct_answer"],
            confidence=1.0, abstained=False, mode="chat",
            route=prep["route"].to_dict(),
            label="From your saved memory"
                if prep.get("memory_used") else None,
        )

    def _image_generate(self, prep: dict) -> tuple[Answer, list]:
        """Generate an image, or honest fallback to retrieved pictures.

        Returns (answer, retrieved_images). Generated images land in
        prep["generated_images"]; retrieved fallback images are
        labelled generated:False / retrieved:True so the UI can
        never present them as AI-generated.
        """
        route = prep["route"]
        prompt = route.image_prompt or prep["question"]
        prep["generated_images"] = []
        if prep["agent_mode"] == CODEMIND_ID:
            prep["image_generation"] = {
                **_public_image_status(), "status": "not_attempted"}
            return Answer(
                question=prep["question"],
                text="I'm CodeMind-1B, I only do coding — switch to "
                     "WiseNtry-1B (or Auto) to generate images.",
                confidence=1.0, abstained=False, mode="chat",
                route=route.to_dict(), label="CodeMind-1B — coding only",
            ), []
        try:
            generated = generate_image(prompt)
        except ImageGenError as exc:
            prep["image_generation"] = {
                **_public_image_status(),
                "configured": exc.category != "not_configured",
                "status": exc.category,
            }
            try:
                retrieved = search_images(
                    prep["image_query"], limit=4, timeout=2.5)
            except Exception:
                retrieved = []
            retrieved = [
                {**img, "generated": False, "retrieved": True}
                for img in retrieved
            ]
            if exc.category == "not_configured":
                text = (
                    "Image generation is not configured on this server "
                    "yet, so I can't create a new image. "
                    + ("Here are retrieved pictures of "
                       f"{prompt} instead — these are existing photos, "
                       "not AI-generated."
                       if retrieved else
                       "I also couldn't find retrieved pictures of "
                       f"{prompt} right now.")
                )
            else:
                text = (
                    "I couldn't generate that image right now "
                    f"({exc.category.replace('_', ' ')}). "
                    + ("Here are retrieved pictures instead — existing "
                       "photos, not AI-generated."
                       if retrieved else
                       "Please try again in a moment.")
                )
            return Answer(
                question=prep["question"], text=text, confidence=1.0,
                abstained=False, mode="image", route=route.to_dict(),
                label="Retrieved pictures — not generated"
                    if retrieved else "Image generation unavailable",
            ), retrieved
        prep["generated_images"] = [generated]
        prep["image_generation"] = {
            **_public_image_status(), "configured": True,
            "status": "generated", "provider": "third-party",
            "model": None,
        }
        return Answer(
            question=prep["question"],
            text=f"Here's your VisionMind-1B image of {prompt}.",
            confidence=1.0, abstained=False, mode="image",
            route=route.to_dict(), label=AI_LABELS["image_generate"],
        ), []

    def _research_answer(self, prep: dict, emit=None) -> Answer:
        """ResearchMind-1B report.

        Engine order: Perplexity Sonar (separate paid API, only when
        PERPLEXITY_API_KEY is set server-side) -> configured server
        AI (NVIDIA Nemotron by default) + WiseNtry retrieval +
        saved memory/documents -> retrieval-only evidence report.
        The active engine is recorded for health/UI disclosure;
        backend dataset names never reach the answer.
        """
        route = prep["route"]
        question = prep["question"]
        perplexity_error = None
        def _emit(stage, label, sources=None):
            if emit:
                src = normalize_research_sources(
                    sources if sources is not None
                    else prep.get("research_sources") or [])
                emit({"stage": stage, "label": label,
                      "plan": research_plan(question),
                      "sources": src, "count": len(src)})
        _emit("searching", "Searching websites…", [])
        if perplexity_config() is not None:
            try:
                result = call_perplexity(
                    question, prep["history"],
                    context=prep.get("context"),
                    language=prep.get("reply_language"),
                    language_script=prep.get("reply_language_script"))
                _info = understand_query(question)
                _kept = filter_sources(
                    _info, result["citations"], limit=8)
                # Keep provider citations only if they pass the
                # same relevance gate; never show unrelated ones.
                result = {**result, "citations": _kept,
                          "text": prune_answer(
                              question, result["text"], "research",
                              max_citation=len(_kept) or None)}
                prep["research_sources"] = result["citations"]
                _emit("reading", f"Reading {len(normalize_research_sources(result['citations']))} websites")
                _emit("comparing", "Comparing sources")
                _emit("writing", "Writing your answer")
                prep["research_engine"] = \
                    f"perplexity:{result['model']}"
                return Answer(
                    question=question, text=result["text"],
                    confidence=0.85 if result["citations"] else 0.65,
                    abstained=False, mode="research",
                    route=route.to_dict(), label=AI_LABELS["research"],
                    sources_used=["Sources checked"]
                    if result["citations"] else [],
                )
            except ResearchError as exc:
                perplexity_error = exc
        # Fallback: real Wikipedia sources + retrieval + server AI.
        wiki = []
        info = understand_query(question)
        try:
            lang = prep.get("reply_language") or route.language or "en"
            lang = lang if lang in ("en", "hi", "te", "de") else "en"
            candidates = []
            # Parallel subqueries with a tight timeout: research
            # latency is the slowest query, not the sum.
            _subs = info.subqueries[:3] \
                if prep.get("speed") == "instant" \
                else info.subqueries
            _timeout = 2.5 if prep.get("speed") == "instant" else 3.5
            with ThreadPoolExecutor(
                    max_workers=min(6, len(_subs))) as pool:
                for found in pool.map(
                        lambda sub: search_sources(
                            sub, limit=6, timeout=_timeout,
                            language=lang),
                        _subs):
                    candidates.extend(found)
            # Only sources actually about the question survive;
            # unrelated search hits never reach answer or UI.
            wiki = filter_sources(info, candidates, limit=8)
        except Exception:
            wiki = []
        if wiki:
            prep["research_sources"] = wiki
            _emit("reading", f"Reading {len(wiki)} websites")
        else:
            _emit("reading", "Reading sources")
        self._widen_if_needed(prep)
        results = prep["retriever"].search(
            prep["retrieval_query"], top_k=max(prep["top_k"], 5),
            source=prep["source"],
            allowed_sources=prep["allowed_sources"],
        )
        confidence = confidence_score(prep["retrieval_query"], results)
        config = env_llm_config()
        if config is not None:
            # v10.4: weak/no evidence + AI configured => answer
            # from general knowledge, labelled not-live-web, with
            # verify steps.  Never abstain on general science
            # (e.g. ocean tides) just because retrieval/web missed.
            strong = confidence >= prep.get("threshold", 0.57)
            evidence = "\n\n".join(
                f"[{i}] {r.chunk.text[:700]}"
                for i, r in enumerate(results[:5], start=1)
                if r.score > 0) if strong else ""
            if wiki:
                wiki_ev = "\n\n".join(
                    f"[{i}] {w['title']} ({w['source']}): {w.get('snippet','')}"
                    for i, w in enumerate(wiki, start=1))
                evidence = (evidence + "\n\n" + wiki_ev).strip()
                strong = True
            context = prep.get("context") or ""
            if evidence:
                context = (context + "\n\nEvidence checked "
                           "(cite as [n], never name backend "
                           "datasets). Synthesise, do not dump "
                           "snippets: direct answer first, then a "
                           "comparison/ranking table when the user "
                           "asked to compare, rank or find "
                           "alternatives, using only this evidence "
                           "for factual claims:\n" + evidence).strip()
            _emit("comparing", "Comparing sources")
            _emit("writing", "Writing your answer")
            intent = "research" if strong else "research_general"
            ai_error = None
            try:
                text = call_ai(config, general_messages(
                    question, prep["history"], intent,
                    context or None,
                    language=prep.get("reply_language"),
                    language_script=prep.get("reply_language_script")))
                if looks_like_research_abstention(text):
                    text = call_ai(config, general_messages(
                        question, prep["history"],
                        "research_general", prep.get("context"),
                        language=prep.get("reply_language"),
                    language_script=prep.get("reply_language_script")))
                    strong = False
            except AIError as exc:
                ai_error = exc
                # One simpler general-knowledge retry (no evidence
                # stuffing) before any retrieval-only fallback.
                try:
                    text = call_ai(config, general_messages(
                        question, prep["history"],
                        "research_general", prep.get("context"),
                        language=prep.get("reply_language"),
                    language_script=prep.get("reply_language_script")))
                    strong = False
                    ai_error = None
                except AIError:
                    text = None
            if text:
                citations = [
                    Citation(i, r.chunk.source, r.chunk.heading,
                             r.chunk.chunk_id)
                    for i, r in enumerate(results[:4], start=1)
                    if r.score > 0
                ] if strong else []
                prep["research_engine"] = (
                    f"server-ai:{ai_status()['ai_model']}+retrieval"
                    if strong else
                    f"server-ai:{ai_status()['ai_model']}"
                    "+general-knowledge")
                return Answer(
                    question=question,
                    text=ensure_research_sections(
                        prune_answer(
                            question, text, "research",
                            max_citation=len(wiki) or None),
                        general=not strong),
                    confidence=max(confidence, 0.55),
                    abstained=False, citations=citations,
                    results=results if strong else [],
                    mode="research",
                    route=route.to_dict(),
                    label=AI_LABELS["research"] if strong
                    else RESEARCH_GENERAL_LABEL,
                    sources_used=(["Online sources"] if wiki else
                                  ["Sources checked"] if citations else []),
                    ai_error=perplexity_error.category
                    if perplexity_error else None,
                    ai_error_detail=perplexity_error.detail
                    if perplexity_error else None,
                )
        if wiki:
            _emit("comparing", "Comparing sources")
            _emit("writing", "Writing your answer")
            prep["research_engine"] = "wikipedia"
            return Answer(
                question=question,
                text=synthesize(
                    info, wiki,
                    prep.get("reply_language") or route.language,
                    prep.get("reply_language_script")),
                confidence=0.7 if len(wiki) >= 2 else 0.4,
                abstained=len(wiki) < 2, mode="research",
                route=route.to_dict(), label=AI_LABELS["research"],
                sources_used=["Online sources"])
        prep["research_engine"] = "retrieval-only"
        answer = answer_question(
            prep["retriever"], question, top_k=prep["top_k"],
            use_llm=False, source=prep["source"],
            allowed_sources=prep["allowed_sources"],
            retrieval_query=prep["retrieval_query"], route=route,
            has_uploads=bool(prep["uploads"]),
            history=prep["history"], agent=RESEARCHMIND_ID,
            context=prep.get("context"),
        )
        if perplexity_error is not None:
            answer.ai_error = perplexity_error.category
            answer.ai_error_detail = perplexity_error.detail
        return answer

    # -- v11 guest answer cache (10 minutes) ----------------------
    _CACHE_TTL_SECONDS = 600
    _CACHE_MODES = ("chat", "extractive", "general-ai")

    def _cacheable(self, prep: dict) -> bool:
        """Guest, history-free, non-personal answers only."""
        return (
            not prep.get("history")
            and prep.get("user") is None and prep.get("chat_id") is None
            and prep.get("direct_answer") is None
            and prep["route"].intent not in ("image_generate", "research")
        )

    def _cache_get(self, cache_key: str) -> dict | None:
        with self._cache_lock:
            hit = self._cache.get(cache_key)
            if hit and time.time() - hit[0] < self._CACHE_TTL_SECONDS:
                return json.loads(json.dumps(hit[1]))
        return None

    def _cache_put(self, cache_key: str, body: dict) -> None:
        if body.get("mode") not in self._CACHE_MODES \
                or body.get("ai_error") or body.get("abstained"):
            return
        with self._cache_lock:
            if len(self._cache) > 128:
                self._cache.clear()
            self._cache[cache_key] = (
                time.time(), json.loads(json.dumps(body)))

    def ask(self, payload, user: dict | None = None) -> tuple[int, dict]:
        """Validate and answer one /api/ask payload. Returns (status, body)."""
        prep, error = self._prepare(payload, user)
        if error:
            return error
        # Signed-in / chat / direct / image / research answers are
        # personal or non-deterministic: never cached.  Guest
        # chat/extractive/general-ai answers cache for 10 minutes
        # (v11: general-ai included, for speed).
        tool_body = self._tool_body_for_ask(prep, payload)
        if tool_body is not None:
            self._persist_chat(prep, tool_body["answer"])
            return 200, tool_body
        cacheable = self._cacheable(prep)
        cache_key = self._cache_key(prep)
        if cacheable:
            hit = self._cache_get(cache_key)
            if hit is not None:
                return 200, hit
        if prep.get("direct_answer") is not None:
            answer = self._direct_answer(prep)
            body = self._body_from_answer(prep, answer, [])
            self._persist_chat(prep, body["answer"])
            return 200, body
        if prep["route"].intent == "image_generate":
            answer, images = self._image_generate(prep)
            body = self._body_from_answer(prep, answer, images)
            self._persist_chat(prep, body["answer"])
            return 200, body
        if prep["route"].intent == "research" and prep["agent_mode"] \
                not in (CODEMIND_ID, VISIONMIND_ID):
            executor = ThreadPoolExecutor(max_workers=1)
            image_future = (
                executor.submit(search_images, prep["image_query"],
                                limit=4, timeout=2.5)
                if prep["want_images"] else None
            )
            answer = self._research_answer(prep)
            images = []
            if image_future is not None:
                try:
                    images = image_future.result(timeout=2.8)
                except Exception:
                    images = []
            executor.shutdown(wait=False)
            body = self._body_from_answer(prep, answer, images)
            self._persist_chat(prep, body["answer"])
            return 200, body
        self._widen_if_needed(prep)
        # Image retrieval runs in parallel with a short bounded wait
        # and can never block the text answer for long.
        executor = ThreadPoolExecutor(max_workers=1)
        image_future = (
            executor.submit(search_images, prep["image_query"],
                            limit=4, timeout=2.5)
            if prep["want_images"] else None
        )
        answer = answer_question(
            prep["retriever"],
            prep["question"],
            top_k=prep["top_k"],
            use_llm=True,
            source=prep["source"],
            allowed_sources=prep["allowed_sources"],
            confidence_threshold=prep["threshold"],
            retrieval_query=prep["retrieval_query"],
            route=prep["route"],
            has_uploads=bool(prep["uploads"]),
            history=prep["history"],
            agent=prep["agent_mode"],
            context=prep.get("context"),
        )
        images: list = []
        if image_future is not None:
            try:
                images = image_future.result(timeout=2.8)
            except Exception:
                images = []
        executor.shutdown(wait=False)
        body = self._body_from_answer(prep, answer, images)
        self._persist_chat(prep, body["answer"])
        if cacheable:
            self._cache_put(cache_key, body)
        return 200, body

    def ask_stream(self, payload, user: dict | None = None):
        """Yield SSE events: meta, progress*, delta*, done (or error).

        Meta is first, then v11 progress events
        {"stage", "label", "percent"}: searching/reading/writing
        for answers, queued/generating/refining for image
        generation (run in a thread, percent capped below 100
        while waiting), searching/reading/writing for research,
        and a final done progress at 100 before the done event.
        Greetings stream instantly, document answers stream AI
        tokens (extractive sentences on AI failure), and general
        questions stream labelled AI/online answers.
        """
        prep, error = self._prepare(payload, user)
        if error:
            yield {"event": "error",
                   "data": {**error[1], "_http_status": error[0]}}
            return
        route = prep["route"]
        yield {"event": "meta", "data": {
            "model": prep["active_agent"],
            "active_agent": prep["active_agent"],
            "agent_mode": prep["agent_mode"],
            "auto_switched": prep["auto_switched"],
            "route": route.to_dict(),
            "intent": route.intent,
            "chat_id": prep.get("chat_id"),
            "reply_language": prep.get("reply_language"),
        }}

        tool_body = self._tool_body_for_ask(prep, payload)
        if tool_body is not None:
            yield {"event": "progress", "data": {
                "stage": "tool", "label": "Running backend tool",
                "percent": 90}}
            yield {"event": "delta",
                   "data": {"text": tool_body["answer"]}}
            yield {"event": "progress", "data": {
                "stage": "done", "label": "Done", "percent": 100}}
            self._persist_chat(prep, tool_body["answer"])
            yield {"event": "done", "data": tool_body}
            return

        def _progress(stage: str, label: str, percent: int) -> dict:
            return {"event": "progress", "data": {
                "stage": stage, "label": label,
                "percent": max(0, min(100, int(percent)))}}

        def _run_with_progress(fn, stages):
            """Run fn in a thread, yielding honest progress stages.

            Percent only reaches 100 in the final done progress;
            while waiting it is capped at 90.
            """
            pool = ThreadPoolExecutor(max_workers=1)
            future = pool.submit(fn)
            index = 0
            try:
                while True:
                    stage, label, percent = stages[
                        min(index, len(stages) - 1)]
                    yield _progress(stage, label, min(percent, 90))
                    index += 1
                    try:
                        return future.result(timeout=0.35)
                    except FuturesTimeout:
                        continue
            finally:
                pool.shutdown(wait=False)

        # v11 guest cache (10 min, incl. general-ai) for streams too.
        cacheable = self._cacheable(prep)
        cache_key = self._cache_key(prep)
        if cacheable:
            hit = self._cache_get(cache_key)
            if hit is not None:
                yield _progress("writing", "Writing answer", 90)
                yield {"event": "delta",
                       "data": {"text": hit.get("answer") or ""}}
                yield _progress("done", "Done", 100)
                yield {"event": "done", "data": hit}
                return
        executor = ThreadPoolExecutor(max_workers=1)
        image_future = (
            executor.submit(search_images, prep["image_query"],
                            limit=4, timeout=2.5)
            if prep["want_images"] else None
        )
        from .ingest import split_sentences

        def _sentence_deltas(text: str):
            sentences = split_sentences(text) or [text]
            for i, sentence in enumerate(sentences):
                yield {"event": "delta",
                       "data": {"text": ("" if i == 0 else " ") + sentence}}

        answer = None
        stream_images: list | None = None
        if route.intent not in ("image_generate", "research") \
                and (prep.get("direct_answer") is not None
                     or route.intent in ("greeting", "thanks", "help",
                                         "coding", "conversation",
                                         "creative", "math", "writing",
                                         "clarify", "follow_up")
                     or prep["agent_mode"] == CODEMIND_ID):
            yield _progress("writing", "Writing answer", 40)
        if prep.get("direct_answer") is not None:
            answer = self._direct_answer(prep)
            stream_images = []
            yield {"event": "delta", "data": {"text": answer.text}}
        elif route.intent == "image_generate":
            answer, stream_images = yield from _run_with_progress(
                lambda: self._image_generate(prep),
                [("queued", "Queued", 5),
                 ("generating", "Generating image", 35),
                 ("generating", "Generating image", 55),
                 ("refining", "Refining image", 75),
                 ("refining", "Refining image", 90)])
            yield {"event": "delta", "data": {"text": answer.text}}
        elif route.intent == "research" and prep["agent_mode"] \
                not in (CODEMIND_ID, VISIONMIND_ID):
            import queue as _queue
            _q = _queue.Queue()
            _perc = {"searching": 20, "reading": 45,
                     "comparing": 65, "writing": 85}
            def _emit_research(ev):
                _q.put(ev)
            _pool = ThreadPoolExecutor(max_workers=1)
            _fut = _pool.submit(self._research_answer, prep,
                                _emit_research)
            yield {"event": "research", "data": {
                "stage": "planning", "label": "Planning research",
                "plan": research_plan(prep["question"]),
                "sources": [], "count": 0}}
            while not _fut.done() or not _q.empty():
                try:
                    ev = _q.get(timeout=0.2)
                except _queue.Empty:
                    continue
                yield {"event": "research", "data": ev}
                yield _progress(ev["stage"], ev["label"],
                                _perc.get(ev["stage"], 50))
            _pool.shutdown(wait=False)
            answer = _fut.result()
            yield {"event": "delta", "data": {
                "text": answer.text.split("\n\nSources:")[0].strip()}}
        elif route.intent in ("greeting", "thanks", "help") and \
                prep["agent_mode"] != CODEMIND_ID:
            answer = chat_answer(prep["question"], route)
            yield from _sentence_deltas(answer.text)
        elif route.intent in ("correction", "language"):
            # Verified whole-answer path (correction resolution +
            # script verification); streaming unverified tokens
            # would reintroduce the wrong-script failure.
            answer = answer_question(
                prep["retriever"], prep["question"],
                top_k=prep["top_k"], use_llm=True,
                source=prep["source"],
                allowed_sources=prep["allowed_sources"],
                confidence_threshold=prep["threshold"],
                retrieval_query=prep["retrieval_query"], route=route,
                has_uploads=bool(prep["uploads"]),
                history=prep["history"], agent=prep["agent_mode"],
                context=prep.get("context"))
            yield {"event": "delta", "data": {
                "text": answer.text.split("\n\nSources:")[0].strip()}}
        elif route.intent in ("coding", "conversation", "creative",
                              "math", "writing", "clarify",
                              "follow_up", "general") or \
                prep["agent_mode"] == CODEMIND_ID:
            # v5: coding/chat/creative generate via server AI with a
            # tailored prompt (CodeMind-1B when active); manual
            # CodeMind non-coding redirects via answer_question.
            config = env_llm_config()
            manual_redirect = (
                prep["agent_mode"] == CODEMIND_ID
                and route.intent != "coding"
            )
            streamed = ""
            ai_error = None
            ai_error_detail = None
            if config is not None and not manual_redirect \
                    and route.intent != "clarify":
                prompt_intent = (
                    "codemind"
                    if prep["active_agent"] == CODEMIND_NAME
                    else "general" if route.intent in (
                        "follow_up", "clarify", "correction")
                    else route.intent
                )
                try:
                    for piece in stream_chat_text(
                        config,
                        general_messages(
                            prep["question"], prep["history"],
                            prompt_intent, prep.get("context"),
                            language=prep.get("reply_language"),
                            language_script=prep.get(
                                "reply_language_script"),
                        ),
                    ):
                        streamed += piece
                        yield {"event": "delta", "data": {"text": piece}}
                except AIError as exc:
                    ai_error = exc.category
                    ai_error_detail = exc.detail
                    streamed = ""
            if streamed.strip():
                answer = Answer(
                    question=prep["question"], text=streamed.strip(),
                    confidence=1.0, abstained=False, mode="general-ai",
                    route=route.to_dict(),
                    label=(
                        "CodeMind-1B coding answer — not from documents"
                        if prep["active_agent"] == CODEMIND_NAME
                        else AI_LABELS.get(route.intent, GENERAL_LABEL)
                    ),
                )
            else:
                answer = answer_question(
                    prep["retriever"], prep["question"],
                    top_k=prep["top_k"],
                    use_llm=bool(config) and manual_redirect,
                    source=prep["source"],
                    allowed_sources=prep["allowed_sources"],
                    confidence_threshold=prep["threshold"],
                    retrieval_query=prep["retrieval_query"],
                    route=route, has_uploads=bool(prep["uploads"]),
                    history=prep["history"], agent=prep["agent_mode"],
                    context=prep.get("context"),
                )
                if ai_error and not answer.ai_error:
                    answer.ai_error = ai_error
                    answer.ai_error_detail = ai_error_detail
                # Whole-text delta: sentence splitting would mangle
                # fenced code blocks in the offline coding fallback.
                yield {"event": "delta", "data": {
                    "text": answer.text.split("\n\nSources:")[0].strip(),
                }}
        else:
            yield _progress("searching", "Searching sources", 15)
            self._widen_if_needed(prep)
            retriever = prep["retriever"]
            results = retriever.search(
                prep["retrieval_query"], top_k=prep["top_k"],
                source=prep["source"],
                allowed_sources=prep["allowed_sources"],
            )
            confidence = confidence_score(prep["retrieval_query"], results)
            config = env_llm_config()
            yield _progress("reading", "Reading sources", 45)
            if not results or confidence < prep["threshold"]:
                # v11: weak local sources + not own-document ->
                # online sources first (Perplexity), then general
                # AI streaming, then honest abstention.
                if not route.document_only \
                        and perplexity_config() is not None:
                    online = yield from _run_with_progress(
                        lambda: online_answer(
                            prep["question"], route, prep["history"],
                            context=prep.get("context"),
                            results=results, confidence=confidence),
                        [("searching", "Searching online sources", 55),
                         ("reading", "Reading online sources", 70),
                         ("writing", "Writing answer", 85),
                         ("writing", "Writing answer", 90)])
                    if online is not None:
                        answer = online
                        prep["research_sources"] = \
                            online.online_sources
                        prep["research_engine"] = "perplexity"
                        yield {"event": "delta", "data": {
                            "text": answer.text.split(
                                "\n\nSources:")[0].strip()}}
                if answer is None and config is not None \
                        and not route.document_only:
                    yield _progress("writing", "Writing answer", 70)
                    streamed = ""
                    ai_error = None
                    ai_error_detail = None
                    try:
                        for piece in stream_chat_text(
                            config,
                            general_messages(
                                prep["question"], prep["history"],
                                context=prep.get("context"),
                                language=prep.get("reply_language"),
                    language_script=prep.get("reply_language_script")),
                        ):
                            streamed += piece
                            yield {"event": "delta", "data": {"text": piece}}
                    except AIError as exc:
                        ai_error = exc.category
                        ai_error_detail = exc.detail
                    if streamed.strip():
                        answer = Answer(
                            question=prep["question"], text=streamed.strip(),
                            confidence=confidence, abstained=False,
                            results=results, mode="general-ai",
                            route=route.to_dict(), label=GENERAL_LABEL,
                        )
                    else:
                        answer = Answer(
                            question=prep["question"],
                            text=abstain_message(
                                prep.get("reply_language")
                                or route.language,
                                prep.get("reply_language_script")),
                            confidence=confidence, abstained=True,
                            results=results, mode="extractive",
                            ai_error=ai_error,
                            ai_error_detail=ai_error_detail,
                            llm_error=(
                                f"AI unavailable ({ai_error.replace('_', ' ')}) "
                                "— answered from documents instead."
                                if ai_error else None
                            ),
                            route=route.to_dict(),
                        )
                        yield from _sentence_deltas(answer.text)
                elif answer is None:
                    yield _progress("writing", "Writing answer", 70)
                    # Reuse answer_question for the honest-abstain /
                    # CV-upload guidance wording (no AI call happens
                    # on this path: document-only or no AI configured).
                    answer = answer_question(
                        retriever, prep["question"], top_k=prep["top_k"],
                        use_llm=config is not None,
                        source=prep["source"],
                        allowed_sources=prep["allowed_sources"],
                        confidence_threshold=prep["threshold"],
                        retrieval_query=prep["retrieval_query"],
                        route=route, has_uploads=bool(prep["uploads"]),
                        history=prep["history"], agent=prep["agent_mode"],
                    )
                    yield from _sentence_deltas(
                        answer.text.split("\n\nSources:")[0].strip()
                    )
            else:
                streamed = ""
                ai_error = None
                ai_error_detail = None
                yield _progress("writing", "Writing answer", 70)
                if config is not None:
                    from .answer import SYSTEM_PROMPT, _grounded_prompt
                    prompt, _cites = _grounded_prompt(
                        prep["question"], results, prep.get("context"),
                        language=prep.get("reply_language"),
                    language_script=prep.get("reply_language_script"))
                    try:
                        for piece in stream_chat_text(config, [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ]):
                            streamed += piece
                            yield {"event": "delta", "data": {"text": piece}}
                    except AIError as exc:
                        ai_error = exc.category
                        ai_error_detail = exc.detail
                        streamed = ""
                if streamed.strip():
                    citations = [
                        Citation(
                            i, r.chunk.source, r.chunk.heading,
                            r.chunk.chunk_id,
                            dataset=str(r.chunk.metadata.get("dataset", "")),
                            row_id=r.chunk.metadata.get("row_id"),
                        )
                        for i, r in enumerate(results[:4], start=1)
                    ]
                    from .answer import _sources_used
                    answer = Answer(
                        question=prep["question"],
                        text=streamed.strip() + "\n\n" + format_citations(citations),
                        confidence=confidence, abstained=False,
                        citations=citations, results=results, mode="ai",
                        route=route.to_dict(),
                        sources_used=_sources_used(results, citations),
                    )
                else:
                    answer = extractive_answer(
                        prep["question"], results, confidence,
                        prep.get("reply_language") or route.language,
                        prep.get("reply_language_script"))
                    from .answer import _with_context_note
                    answer = _with_context_note(answer, prep.get("context"))
                    answer.route = route.to_dict()
                    from .answer import _sources_used
                    answer.sources_used = _sources_used(
                        results, answer.citations
                    )
                    if ai_error:
                        answer.ai_error = ai_error
                        answer.ai_error_detail = ai_error_detail
                        answer.llm_error = (
                            f"AI unavailable ({ai_error.replace('_', ' ')}) "
                            "— answered from documents instead."
                        )
                    yield from _sentence_deltas(
                        answer.text.split("\n\nSources:")[0].strip()
                    )
        images: list = []
        if stream_images is not None:
            images = stream_images
        elif image_future is not None:
            try:
                images = image_future.result(timeout=2.8)
            except Exception:
                images = []
        executor.shutdown(wait=False)
        if answer is not None and not answer.abstained:
            answer.text = prune_answer(
                prep["question"], answer.text, route.intent)
        answer.active_agent = prep["active_agent"]
        answer.agent_mode = prep["agent_mode"]
        answer.auto_switched = prep["auto_switched"]
        body = self._body_from_answer(prep, answer, images)
        self._persist_chat(prep, body["answer"])
        if cacheable:
            self._cache_put(cache_key, body)
        yield _progress("done", "Done", 100)
        yield {"event": "done", "data": body}


def make_handler(app: RagWebApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"WiseNtryAI/{RELEASE_VERSION}"
        sys_version = ""  # do not fingerprint the Python version

        def log_message(self, format, *args):  # noqa: A002 - stdlib name
            # Keep the console clean and never log request bodies or
            # headers (uploads and questions are private user data).
            pass

        # -- helpers ---------------------------------------------------

        def _security_headers(self) -> None:
            for name, value in SECURITY_HEADERS.items():
                self.send_header(name, value)
            if self._is_https():
                self.send_header(
                    "Strict-Transport-Security",
                    "max-age=31536000; includeSubDomains")
            # Same-origin only: no Access-Control-Allow-Origin is
            # ever emitted, so cross-origin browser reads are blocked
            # by the browser's same-origin policy.

        def _send_json(self, status: int, payload: dict,
                       extra_headers: dict | None = None) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._security_headers()
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def send_error(self, code, message=None, explain=None):
            # Generic JSON for malformed requests too — never the
            # stdlib HTML error page, never internals.
            try:
                self._send_json(code, {"error": "Request could not be processed."})
            except Exception:
                pass

        def _client_id(self) -> str:
            # Behind the hosting proxy (Render) the socket address is
            # the proxy, so honour the first X-Forwarded-For entry
            # for rate-limit bucketing. Spoofing it only evades the
            # spoofer's own limit; it grants no access.
            forwarded = self.headers.get("X-Forwarded-For") or ""
            # Last entry is appended by the trusted proxy; the
            # first is client-supplied and spoofable (rate limits).
            last = forwarded.split(",")[-1].strip()
            if last and re.fullmatch(r"[0-9A-Fa-f:.]{3,45}", last):
                return last
            return self.client_address[0] if self.client_address else "unknown"

        def _rate_limited(self, bucket: str | None = None) -> bool:
            """True (and 429 already sent) when over the limit."""
            client = self._client_id()
            buckets = ["general"] + ([bucket] if bucket else [])
            for name in buckets:
                allowed, retry_after = app.rate_limiter.check(client, name)
                if not allowed:
                    self._send_json(
                        429,
                        {"error": (
                            "Too many requests — please wait a moment "
                            "and try again."
                        ), "code": "rate_limited"},
                        {"Retry-After": str(retry_after)},
                    )
                    return True
            return False

        def _read_json(self, max_bytes: int):
            if (self.headers.get("Transfer-Encoding") or "").lower() == "chunked":
                return None, (400, {"error": "Chunked request bodies are not supported."})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0:
                return None, (400, {"error": "Invalid or empty request body."})
            if length > max_bytes:
                return None, (413, {"error": "Request body is too large."})
            raw = self.rfile.read(length)
            if len(raw) != length:
                return None, (400, {"error": "Request body was incomplete."})
            try:
                return json.loads(raw.decode("utf-8")), None
            except (ValueError, UnicodeDecodeError):
                return None, (400, {"error": "Request body must be valid JSON."})

        # -- v6 auth helpers ---------------------------------------------

        def _session_token(self) -> str | None:
            cookie = self.headers.get("Cookie") or ""
            found = {}
            for part in cookie.split(";"):
                name, sep, value = part.strip().partition("=")
                if sep and name in (SESSION_COOKIE, LEGACY_SESSION_COOKIE) and value:
                    found[name] = value.strip().strip('"')[:200]
            return found.get(SESSION_COOKIE) or found.get(LEGACY_SESSION_COOKIE)

        def _current_user(self) -> tuple[dict | None, bool]:
            """(user, db_unavailable). Guest -> (None, False)."""
            token = self._session_token()
            if not token:
                return None, False
            try:
                return app.user_from_token(token), False
            except DbError:
                return None, True

        def _is_https(self) -> bool:
            forwarded = (self.headers.get("X-Forwarded-Proto") or "")
            return forwarded.split(",")[0].strip().lower() == "https"

        def _session_cookie_header(self, token: str) -> str:
            max_age = SESSION_TTL_DAYS * 24 * 60 * 60
            header = (
                f"{SESSION_COOKIE}={token}; HttpOnly; SameSite=Lax; "
                f"Path=/; Max-Age={max_age}"
            )
            if self._is_https():
                header += "; Secure"
            return header

        def _clear_cookie_header(self) -> str:
            header = (
                f"{SESSION_COOKIE}=; HttpOnly; SameSite=Lax; "
                "Path=/; Max-Age=0"
            )
            if self._is_https():
                header += "; Secure"
            return header

        def _csrf_ok(self, user: dict | None, path: str) -> bool:
            """Authed mutations need X-WiseNtry-Request: 1.

            Signup/login are exempt (no session exists yet to ride);
            guest ask/upload keep working without the header, exactly
            as before v6. SameSite=Lax is the first line, this custom
            header (which cross-origin forms cannot set) the second.
            """
            if user is None:
                return True
            if path in ("/api/auth/signup", "/api/auth/login"):
                return True
            return ((self.headers.get(CSRF_HEADER) or "").strip() == "1"
                    or (self.headers.get("X-Knov-Request") or "").strip() == "1")

        def _send_csrf_error(self) -> None:
            self._send_json(403, {
                "error": f"Missing {CSRF_HEADER} header.",
                "code": "csrf_required",
            })

        def _send_db_unavailable(self) -> None:
            self._send_json(503, {
                "error": "The database is unavailable right now. "
                         "Please try again in a moment.",
                "code": "db_unavailable",
            })

        @staticmethod
        def _path_id(path: str, prefix: str) -> str | None:
            """Id segment of /api/chats/{id} style paths, or None."""
            if not path.startswith(prefix):
                return None
            rest = unquote(path[len(prefix):])
            if rest and "/" not in rest and len(rest) <= 64 \
                    and re.fullmatch(r"[A-Za-z0-9-]+", rest):
                return rest
            return None

        # -- routes ------------------------------------------------------

        def do_GET(self):  # noqa: N802 - stdlib handler API
            # v10.1: health bypasses rate limiting — it is instant
            # and must always answer (Render checks + UI pill).
            if urlparse(self.path).path != "/api/health" \
                    and self._rate_limited():
                return
            try:
                self._handle_get()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:  # never leak stack traces (or keys)
                self._send_json(500, {"error": "Internal error. Please try again."})

        def _handle_get(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                body = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                if "gzip" in (self.headers.get("Accept-Encoding") or ""):
                    body = gzip.compress(body, compresslevel=6)
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self._security_headers()
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
                return
            if path == "/api/health":
                self._send_json(200, app.health())
                return
            if path == "/api/tools":
                status, body = app.tools_catalog()
                self._send_json(status, body)
                return
            if path == "/api/advanced":
                self._send_json(200, advanced_catalog())
                return
            user, db_down = self._current_user()
            if path == "/api/sources":
                session_id = parse_qs(parsed.query).get("session_id", [None])[0]
                if session_id is not None and not valid_session_id(session_id):
                    self._send_json(400, {"error": "Invalid session_id."})
                    return
                self._send_json(200, app.sources(session_id, user))
                return
            if path == "/api/auth/me":
                if db_down:
                    self._send_db_unavailable()
                    return
                status, body = app.auth_me(user)
                self._send_json(status, body)
                return
            if path == "/api/stats":
                # Guests get corpus counts + zeros, even if DB is down.
                status, body = app.stats(None if db_down else user)
                self._send_json(status, body)
                return
            chat_id = self._path_id(path, "/api/chats/")
            if path == "/api/chats" or chat_id is not None:
                if db_down:
                    self._send_db_unavailable()
                    return
                status, body = (app.list_chats(user) if chat_id is None
                                else app.get_chat(user, chat_id))
                self._send_json(status, body)
                return
            if path == "/api/documents":
                if db_down:
                    self._send_db_unavailable()
                    return
                status, body = app.list_documents(user)
                self._send_json(status, body)
                return
            if path == "/api/timeline":
                if db_down:
                    self._send_db_unavailable()
                    return
                status, body = app.timeline(user)
                self._send_json(status, body)
                return
            ent_get = {
                "/api/enterprise/keys": app.ent_list_keys,
                "/api/enterprise/kb": app.ent_list_kbs,
                "/api/enterprise/webhooks": app.ent_list_webhooks,
                "/api/enterprise/analytics": app.ent_analytics,
            }
            if path in ent_get:
                status, body = ent_get[path](user)
                self._send_json(status, body)
                return
            kb_docs = re.fullmatch(
                r"/api/enterprise/kb/([A-Za-z0-9-]+)/documents", path)
            if kb_docs:
                status, body = app.ent_list_documents(
                    user, kb_docs.group(1))
                self._send_json(status, body)
                return
            if path == "/api/whatsapp/webhook":
                query = {k: v[0] for k, v in
                         parse_qs(parsed.query).items()}
                status, body = app.whatsapp_verify(query)
                if status == 200 and "challenge" in body:
                    raw = body["challenge"].encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(raw)))
                    self._security_headers()
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(raw)
                else:
                    self._send_json(status, body)
                return
            if path == "/api/memory":
                if db_down:
                    self._send_db_unavailable()
                    return
                status, body = app.list_memories(user)
                self._send_json(status, body)
                return
            self._send_json(404, {"error": f"Not found: {path}"})

        def do_HEAD(self):  # noqa: N802 - stdlib handler API
            self.do_GET()

        def do_DELETE(self):  # noqa: N802 - stdlib handler API
            if self._rate_limited():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/api/session":
                    user, _db_down = self._current_user()
                    if not self._csrf_ok(user, path):
                        self._send_csrf_error()
                        return
                    session_id = parse_qs(parsed.query).get(
                        "session_id", [None])[0]
                    status, body = app.clear_session(session_id)
                    self._send_json(status, body)
                    return
                for prefix, deleter in (
                    ("/api/enterprise/keys/", app.ent_revoke_key),
                    ("/api/enterprise/kb/", app.ent_delete_kb),
                    ("/api/enterprise/webhooks/",
                     app.ent_delete_webhook),
                    ("/api/chats/", app.delete_chat),
                    ("/api/documents/", app.delete_document),
                    ("/api/memory/", app.delete_memory),
                ):
                    item_id = self._path_id(path, prefix)
                    if item_id is not None:
                        user, db_down = self._current_user()
                        if db_down:
                            self._send_db_unavailable()
                            return
                        if not self._csrf_ok(user, path):
                            self._send_csrf_error()
                            return
                        status, body = deleter(user, item_id)
                        self._send_json(status, body)
                        return
                self._send_json(404, {"error": f"Not found: {path}"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                self._send_json(500, {"error": "Internal error. Please try again."})

        def _method_not_allowed(self) -> None:
            # Includes OPTIONS: same-origin only, so no CORS
            # preflight is ever granted.
            if self._rate_limited():
                return
            self._send_json(
                405, {"error": "Method not allowed."},
                {"Allow": "GET, HEAD, POST, DELETE"},
            )

        do_OPTIONS = _method_not_allowed  # noqa: N815
        do_PUT = _method_not_allowed  # noqa: N815
        do_PATCH = _method_not_allowed  # noqa: N815

        def do_POST(self):  # noqa: N802 - stdlib handler API
            path = urlparse(self.path).path
            bucket = (
                "ask" if path in ("/api/ask", "/api/ask/stream",
                                  "/api/team", "/api/compare",
                                  "/api/poster", "/api/image-generate", "/api/xray",
                                  "/api/cv-match", "/api/exam", "/api/doc-compare",
                                  "/api/extract-fields", "/api/table-analyze",
                                  "/api/research-sources",
                                  "/api/export")
                else "tools" if path in ("/api/tools/run",
                                         "/api/tools/route",
                                         "/api/task/files",
                                         "/api/task/confirm",
                                         "/api/image-edit")
                else "ask" if path.startswith(("/api/v1/",
                                               "/api/enterprise/"))
                else "tools" if path.startswith("/api/advanced/")
                else "voice" if path == "/api/voice/session"
                else "upload" if path == "/api/upload"
                else "auth" if path in ("/api/auth/signup",
                                        "/api/auth/login")
                else None
            )
            if self._rate_limited(bucket):
                return
            try:
                self._handle_post(path)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:  # never leak stack traces (or keys)
                self._send_json(500, {"error": "Internal error. Please try again."})

        def _handle_post(self, path: str) -> None:
            # Auth endpoints: no CSRF header needed (no session yet);
            # they still accept it. Logout clears the cookie always.
            if path in ("/api/auth/signup", "/api/auth/login"):
                payload, error = self._read_json(MAX_SMALL_BODY_BYTES)
                if error:
                    self._send_json(*error)
                    return
                handler = (app.auth_signup if path.endswith("signup")
                           else app.auth_login)
                status, body, token = handler(payload)
                headers = {}
                if token:
                    headers["Set-Cookie"] = self._session_cookie_header(token)
                self._send_json(status, body, headers)
                return
            if path == "/api/auth/logout":
                user, _db_down = self._current_user()
                if not self._csrf_ok(user, path):
                    self._send_csrf_error()
                    return
                # Body is optional for logout; drain it if present so
                # keep-alive connections stay in sync.
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = 0
                if 0 < length <= MAX_SMALL_BODY_BYTES:
                    self.rfile.read(length)
                status, body = app.auth_logout(self._session_token())
                self._send_json(
                    status, body,
                    {"Set-Cookie": self._clear_cookie_header()})
                return

            if path == "/api/whatsapp/webhook":
                payload, error = self._read_json(MAX_SMALL_BODY_BYTES)
                if error:
                    self._send_json(*error)
                    return
                status, body = app.whatsapp_webhook(payload)
                self._send_json(status, body)
                return
            if path in ("/api/v1/ask", "/api/v1/search"):
                payload, error = self._read_json(MAX_ASK_BODY_BYTES)
                if error:
                    self._send_json(*error)
                    return
                auth = self.headers.get("Authorization") or ""
                raw = auth[7:].strip() if auth.lower().startswith(
                    "bearer ") else (self.headers.get("X-WiseNtry-Api-Key")
                                     or "").strip()
                status, body = app.v1(
                    raw, path.rsplit("/", 1)[1], payload)
                self._send_json(status, body)
                return
            user, db_down = self._current_user()
            if db_down and self._session_token():
                # A session cookie exists but the DB cannot verify it:
                # fail closed instead of silently downgrading to guest
                # (which would lose chat persistence / leak uploads
                # into a guest session).
                self._send_db_unavailable()
                return
            if not self._csrf_ok(user, path):
                self._send_csrf_error()
                return

            if path == "/api/ask/stream":
                payload, error = self._read_json(MAX_ASK_BODY_BYTES)
                if error:
                    self._send_json(*error)
                    return
                # Peek at the first event so validation failures
                # (e.g. model coming soon) are real HTTP errors, not
                # 200s with an SSE error event.
                events = app.ask_stream(payload, user)
                try:
                    first = next(events)
                except StopIteration:
                    first = None
                except Exception:
                    self._send_json(500, {"error": "Internal error. Please try again."})
                    return
                if first is not None and first.get("event") == "error":
                    data = dict(first["data"])
                    status = data.pop("_http_status", 400)
                    self._send_json(status, data)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
                self._security_headers()
                self.end_headers()
                try:
                    def _all_events():
                        if first is not None:
                            yield first
                        yield from events

                    for event in _all_events():
                        chunk = (
                            f"event: {event['event']}\n"
                            f"data: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
                        )
                        self.wfile.write(chunk.encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            routes = {
                "/api/ask": (MAX_ASK_BODY_BYTES,
                             lambda payload: app.ask(payload, user)),
                "/api/upload": (MAX_UPLOAD_BODY_BYTES,
                                lambda payload: app.upload(payload, user)),
                "/api/session/clear": (
                    MAX_ASK_BODY_BYTES,
                    lambda payload: app.clear_session(
                        payload.get("session_id") if isinstance(payload, dict) else None
                    ),
                ),
                "/api/chats": (MAX_SMALL_BODY_BYTES,
                               lambda payload: app.create_chat(user, payload)),
                "/api/memory": (MAX_SMALL_BODY_BYTES,
                                lambda payload: app.create_memory(user, payload)),
                "/api/xray": (MAX_ASK_BODY_BYTES,
                              lambda payload: app.xray(user, payload)),
                "/api/cv-match": (MAX_ASK_BODY_BYTES,
                                  lambda payload: app.cv_match(user, payload)),
                "/api/exam": (MAX_ASK_BODY_BYTES,
                              lambda payload: app.exam(user, payload)),
                "/api/doc-compare": (MAX_ASK_BODY_BYTES,
                                     lambda payload: app.doc_compare(user, payload)),
                "/api/extract-fields": (MAX_ASK_BODY_BYTES,
                                        lambda payload: app.extract_fields_tool(user, payload)),
                "/api/table-analyze": (MAX_ASK_BODY_BYTES,
                                       lambda payload: app.table_analyze(user, payload)),
                "/api/research-sources": (MAX_ASK_BODY_BYTES,
                                          lambda payload: app.research_sources(user, payload)),
                "/api/poster": (MAX_ASK_BODY_BYTES,
                                lambda payload: app.poster(user, payload)),
                "/api/image-generate": (
                    MAX_ASK_BODY_BYTES,
                    lambda payload: app.image_generate(user, payload)),
                "/api/voice/session": (
                    MAX_SMALL_BODY_BYTES,
                    lambda payload: app.voice_session(user, payload)),
                "/api/team": (MAX_ASK_BODY_BYTES,
                              lambda payload: app.team(user, payload)),
                "/api/compare": (MAX_ASK_BODY_BYTES,
                                 lambda payload: app.compare(user, payload)),
                "/api/export": (MAX_ASK_BODY_BYTES,
                                lambda payload: app.export(user, payload)),
                "/api/tools/route": (
                    MAX_SMALL_BODY_BYTES,
                    lambda payload: app.tools_route(user, payload)),
                "/api/tools/run": (
                    MAX_TOOL_BODY_BYTES,
                    lambda payload: app.tools_run(user, payload)),
                "/api/image-edit": (
                    MAX_TOOL_BODY_BYTES,
                    lambda payload: app.image_edit(user, payload)),
                "/api/task/files": (
                    MAX_TOOL_BODY_BYTES,
                    lambda payload: app.task_files(user, payload)),
                "/api/task/confirm": (
                    MAX_SMALL_BODY_BYTES,
                    lambda payload: app.task_confirm(user, payload)),
                "/api/feedback": (MAX_ASK_BODY_BYTES,
                                  lambda payload: app.feedback(user, payload)),
                "/api/preference": (MAX_ASK_BODY_BYTES,
                                    lambda payload: app.preference(user, payload)),
                "/api/feedback/export": (
                    MAX_SMALL_BODY_BYTES,
                    lambda payload: app.feedback_export(user, payload)),
                "/api/whatsapp/webhook": (
                    MAX_SMALL_BODY_BYTES,
                    lambda payload: app.whatsapp_webhook(payload)),
                "/api/enterprise/keys": (
                    MAX_SMALL_BODY_BYTES,
                    lambda payload: app.ent_create_key(user, payload)),
                "/api/enterprise/kb": (
                    MAX_SMALL_BODY_BYTES,
                    lambda payload: app.ent_create_kb(user, payload)),
                "/api/enterprise/webhooks": (
                    MAX_SMALL_BODY_BYTES,
                    lambda payload: app.ent_create_webhook(
                        user, payload)),
                **{f"/api/advanced/{name}": (
                    MAX_ASK_BODY_BYTES,
                    (lambda n: lambda payload: app.advanced(
                        user, f"/api/advanced/{n}", payload))(name))
                   for name in ("workflow/plan", "workflow/run",
                                "memory/extract", "memory/recall",
                                "computer-use/check", "translate",
                                "offline/manifest", "offline/sync",
                                "whatsapp/reply", "eval/run")},
            }
            kb_docs = re.fullmatch(
                r"/api/enterprise/kb/([A-Za-z0-9-]+)/documents", path)
            if kb_docs:
                payload, error = self._read_json(MAX_UPLOAD_BODY_BYTES)
                if error:
                    self._send_json(*error)
                    return
                status, body = app.ent_add_documents(
                    user, kb_docs.group(1), payload)
                self._send_json(status, body)
                return
            if path not in routes:
                self._send_json(404, {"error": f"Not found: {path}"})
                return
            max_bytes, handler = routes[path]
            payload, error = self._read_json(max_bytes)
            if error:
                # Creating a chat with no body is fine (default title).
                if path == "/api/chats" and error[0] == 400 and \
                        not (self.headers.get("Content-Length") or "0").strip("0"):
                    payload = {}
                else:
                    self._send_json(*error)
                    return
            status, body = handler(payload)
            self._send_json(status, body)

    return Handler

def serve(
    corpus: str | Path,
    datasets: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    app = RagWebApp.from_directories(corpus, datasets)
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer.request_queue_size = 128
    server = ThreadingHTTPServer((host, port), make_handler(app))
    health = app.health()
    print(
        f"WiseNtry AI: http://{host}:{port} "
        f"({health['documents']} sources, {health['chunks']} chunks). Ctrl+C to stop."
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
