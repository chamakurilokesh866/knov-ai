"""Free Wikipedia source finder for ResearchMind citations.

Uses the public MediaWiki Action API on the language Wikipedia
(``https://<lang>.wikipedia.org/w/api.php``) -- no API key, no paid
provider.  ``search_sources`` returns citation dicts shaped like the
rest of the app expects::

    {"title": ..., "url": ..., "snippet": ..., "source": ...}

Only pages actually returned by Wikipedia become citations: titles,
URLs and snippets all come from the API response (the canonical URL
is taken from ``fullurl`` when present, otherwise derived
deterministically from the API-returned title).  Nothing is invented
-- on any network, HTTP or payload failure the result is ``[]`` so
callers can fall back to general knowledge and say so honestly.

Supported languages are English, Hindi, Telugu and German
(``en``/``hi``/``te``/``de``); anything else is rejected before a
request is built, so the language can never steer the request to an
arbitrary host.
"""

from __future__ import annotations

import html
import inspect
import json
import math
import re
import urllib.parse
import threading
import time
import urllib.request

__all__ = [
    "SUPPORTED_LANGUAGES",
    "USER_AGENT",
    "search_sources",
]

SUPPORTED_LANGUAGES = frozenset({"en", "hi", "te", "de"})

DEFAULT_LIMIT = 5
MAX_LIMIT = 20
DEFAULT_TIMEOUT = 8.0
MAX_TIMEOUT = 30.0
MAX_QUERY_CHARS = 300
MAX_SNIPPET_CHARS = 500
_MAX_RESPONSE_BYTES = 1_000_000

# Wikimedia's User-Agent policy asks for a descriptive agent with a
# way to contact the operator; a bare library default gets throttled.
USER_AGENT = (
    "WiseNtryAI/1.0 (+https://github.com/chamakurilokesh866/knov-ai) "
    "Python-urllib"
)

_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()
_CACHE_TTL = 900.0  # 15 min: repeat research is instant

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def _validate_language(language: object) -> str:
    """Normalise ``language`` to a supported Wikipedia code.

    ``None`` means "no preference" and defaults to English.  Locale
    forms such as ``en-US`` or ``te_IN`` reduce to their primary
    subtag.  Anything else raises ``ValueError`` -- the code becomes
    a hostname, so it is never passed through unchecked.
    """
    if language is None:
        return "en"
    if not isinstance(language, str):
        raise ValueError(
            f"language must be a string, got {type(language).__name__}")
    code = language.strip().lower().replace("_", "-").split("-", 1)[0]
    if code not in SUPPORTED_LANGUAGES:
        raise ValueError(
            "unsupported language "
            f"{language!r}; expected one of "
            f"{sorted(SUPPORTED_LANGUAGES)}")
    return code


def _validate_limit(limit: object) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(
            f"limit must be an int, got {type(limit).__name__}")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    return min(limit, MAX_LIMIT)


def _validate_timeout(timeout: object) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError(
            f"timeout must be a number, got {type(timeout).__name__}")
    value = float(timeout)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("timeout must be a positive, finite number")
    return min(value, MAX_TIMEOUT)


def _build_request(query: str, limit: int, language: str):
    """Build the MediaWiki search request (generator=search).

    ``prop=extracts|info`` with ``inprop=url`` returns each hit's
    plain-text intro extract and canonical ``fullurl`` in the same
    call, so no second round-trip (and no guessed URL) is needed.
    """
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": "0",
        "gsrwhat": "text",
        "gsrlimit": str(limit),
        "prop": "extracts|info",
        "exintro": "1",
        "explaintext": "1",
        "exsentences": "3",
        "exlimit": str(limit),
        "inprop": "url",
        "redirects": "1",
    }
    url = (
        f"https://{language}.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode(params)
    )
    return urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Accept-Language": language,
        },
        method="GET",
    )


def _call_opener(opener, request, timeout: float):
    """Call ``opener`` urlopen-style, tolerating simpler fakes.

    Accepts a callable like ``urllib.request.urlopen`` (with or
    without a ``timeout`` parameter) or an opener object exposing
    ``.open`` (e.g. ``OpenerDirector``).
    """
    target = opener
    if not callable(target):
        target = getattr(target, "open", None)
    if not callable(target):
        raise TypeError("opener must be callable or expose .open()")
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_timeout = (
        "timeout" in params
        or any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in params.values())
        or not params  # builtin without introspectable signature
    )
    if accepts_timeout:
        return target(request, timeout=timeout)
    return target(request)


def _read_payload(response) -> dict | None:
    """Read/decode a response into a dict, or ``None`` on failure."""
    # A fake (or a future client) may hand back the payload directly.
    if isinstance(response, dict):
        return response
    status = getattr(response, "status", None)
    if status is None and callable(getattr(response, "getcode", None)):
        status = response.getcode()
    if isinstance(status, int) and status >= 400:
        return None
    if isinstance(response, (bytes, bytearray, str)):
        raw = response
    else:
        read = getattr(response, "read", None)
        if not callable(read):
            return None
        try:
            raw = read(_MAX_RESPONSE_BYTES + 1)
        except TypeError:
            raw = read()
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > _MAX_RESPONSE_BYTES:
            return None
        raw = bytes(raw).decode("utf-8", errors="replace")
    if not isinstance(raw, str) or not raw.strip():
        return None
    data = json.loads(raw)
    return data if isinstance(data, dict) else None


def _clean_snippet(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = _SPACE_RE.sub(" ", html.unescape(_TAG_RE.sub("", value)))
    text = re.sub(r"\s+([.,;:!?])", r"\1", text).strip()
    if len(text) > MAX_SNIPPET_CHARS:
        text = text[:MAX_SNIPPET_CHARS].rsplit(" ", 1)[0].rstrip() + "…"
    return text


def _page_url(page: dict, title: str, language: str) -> str | None:
    """Canonical URL for an API-returned page, or ``None`` to skip it.

    Prefers the API's own ``fullurl`` but only when it really points
    at this language's Wikipedia over HTTPS; otherwise derives the
    standard article URL from the API-returned title.
    """
    host = f"{language}.wikipedia.org"
    fullurl = page.get("fullurl")
    if isinstance(fullurl, str) and fullurl.strip():
        parsed = urllib.parse.urlparse(fullurl.strip())
        if parsed.scheme == "https" and parsed.hostname == host:
            return fullurl.strip()
        return None  # API gave a foreign URL: do not cite it.
    slug = urllib.parse.quote(title.replace(" ", "_"), safe="()")
    return f"https://{host}/wiki/{slug}"


def _citations_from_payload(
        payload: dict, language: str, limit: int) -> list[dict]:
    if "error" in payload:
        return []
    query = payload.get("query")
    if not isinstance(query, dict):
        return []
    pages = query.get("pages")
    if isinstance(pages, dict):  # formatversion=1 shape
        pages = list(pages.values())
    if not isinstance(pages, list):
        # list=search shape: title + HTML snippet, no fullurl.
        pages = query.get("search")
    if not isinstance(pages, list):
        return []

    def rank(page: object) -> int:
        if isinstance(page, dict) and isinstance(page.get("index"), int):
            return page["index"]
        return 0

    citations: list[dict] = []
    seen: set[str] = set()
    for page in sorted(pages, key=rank):
        if not isinstance(page, dict) or "missing" in page:
            continue
        if page.get("ns", 0) != 0:
            continue
        title = page.get("title")
        if not isinstance(title, str) or not title.strip():
            continue
        title = _SPACE_RE.sub(" ", title).strip()
        url = _page_url(page, title, language)
        if url is None or url in seen:
            continue
        seen.add(url)
        snippet = _clean_snippet(
            page.get("extract") or page.get("snippet") or "")
        citations.append({
            "title": title,
            "url": url,
            "snippet": snippet,
            "source": f"{language}.wikipedia.org",
        })
        if len(citations) >= limit:
            break
    return citations


def search_sources(
    query: str,
    limit: int = DEFAULT_LIMIT,
    timeout: float = DEFAULT_TIMEOUT,
    opener=None,
    *,
    language: str | None = "en",
) -> list[dict]:
    """Find real Wikipedia sources for ``query``.

    Args:
        query: Search text.  Empty/whitespace returns ``[]``
            without any request.
        limit: Maximum citations (1..20; larger values clamp to 20).
        timeout: Per-request timeout in seconds (clamped to 30).
        opener: Injectable urlopen-style callable for tests;
            defaults to ``urllib.request.urlopen``.
        language: ``en``, ``hi``, ``te`` or ``de`` (locale forms
            like ``en-US`` accepted; ``None`` means English).

    Returns:
        A list of ``{"title", "url", "snippet", "source"}`` dicts in
        Wikipedia's relevance order, or ``[]`` on any network, HTTP
        or payload failure.  Sources are never invented.

    Raises:
        ValueError: For an unsupported language, a non-positive or
            non-integer ``limit``, or a non-positive/non-finite
            ``timeout`` (programmer errors, caught before any I/O).
        TypeError: If ``query`` is not a string.
    """
    if not isinstance(query, str):
        raise TypeError(
            f"query must be a string, got {type(query).__name__}")
    code = _validate_language(language)
    capped_limit = _validate_limit(limit)
    capped_timeout = _validate_timeout(timeout)
    text = _SPACE_RE.sub(" ", query).strip()[:MAX_QUERY_CHARS].strip()
    if not text:
        return []
    cache_key = (text.lower(), capped_limit, code)
    if opener is None:
        with _CACHE_LOCK:
            hit = _CACHE.get(cache_key)
            if hit and time.time() - hit[0] < _CACHE_TTL:
                return [dict(c) for c in hit[1]]

    request = _build_request(text, capped_limit, code)
    open_fn = urllib.request.urlopen if opener is None else opener
    try:
        response = _call_opener(open_fn, request, capped_timeout)
        if hasattr(response, "__enter__") and hasattr(response, "__exit__"):
            with response as entered:
                payload = _read_payload(entered)
        else:
            payload = _read_payload(response)
    except Exception:
        # Network error, HTTP error, timeout, bad JSON, a broken
        # fake -- all mean "no sources", never a crash and never a
        # fabricated citation.
        return []
    if payload is None:
        return []
    result = _citations_from_payload(payload, code, capped_limit)
    if opener is None and result:
        with _CACHE_LOCK:
            if len(_CACHE) > 256:
                _CACHE.clear()
            _CACHE[cache_key] = (time.time(),
                                 [dict(c) for c in result])
    return result
