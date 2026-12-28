"""Relevant image retrieval from Wikimedia Commons and Openverse.

Free, no API key. Images are *retrieved*, never generated, and every
result carries its title, source page and licence/attribution so the
UI can credit the creator. Any failure (offline, timeout, no
results) returns an empty list — image lookup must never break or
block the text answer.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

USER_AGENT = "WiseNtryAI/2.0 (bilingual RAG assistant; educational project)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"

# Words that signal the user actually wants to *see* something.
_IMAGE_INTENT = frozenset({
    "image", "images", "picture", "pictures", "photo", "photos",
    "show", "look", "looks", "bild", "bilder", "foto", "fotos",
    "zeige", "zeigen", "aussieht", "aussehen",
})
# Concrete visual subjects worth illustrating even without "show me".
_VISUAL_SUBJECTS = frozenset({
    "paris", "eiffel", "tower", "mountain", "mountains",
    "river", "ocean", "sea", "desert", "forest", "island",
    "planet", "moon", "earth", "mars", "sun", "star",
    "animal", "elephant", "tiger", "penguin", "heart", "brain",
    "wall", "castle", "bridge", "volcano", "waterfall", "glacier",
    "berg", "fluss", "meer", "insel", "planet", "mond",
    "erde", "tier", "herz", "gehirn", "mauer", "schloss", "brücke",
    # Concrete everyday topics where a labelled retrieved image
    # helps a detailed explanation (relevance filter still gates).
    "student", "students", "university", "college", "school",
    "germany", "berlin", "india", "job", "work", "office",
    "train", "metro", "food", "cricket", "festival", "temple",
    "hospital", "doctor", "money", "bank", "phone", "computer",
    "werkstudent", "campus", "library", "market", "village",
    "city", "farm", "rain", "monsoon", "solar", "rocket",
})


def wants_images(question: str) -> bool:
    """Heuristic: explicit image request or a visual subject."""
    words = set(re.findall(r"[a-zäöüß]+", question.lower()))
    return bool(words & _IMAGE_INTENT) or bool(words & _VISUAL_SUBJECTS)


def _clean_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def _get_json(url: str, timeout: float) -> dict:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def search_commons(query: str, *, limit: int = 4, timeout: float = 6.0) -> list[dict]:
    """Wikimedia Commons image search with licence/attribution metadata."""
    params = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,  # File:
        "gsrlimit": limit * 2,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": 480,
    })
    try:
        data = _get_json(f"{COMMONS_API}?{params}", timeout)
    except Exception:
        return []
    pages = (data.get("query") or {}).get("pages") or {}
    results: list[dict] = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 999)):
        info = (page.get("imageinfo") or [{}])[0]
        thumb = info.get("thumburl") or info.get("url")
        if not thumb:
            continue
        meta = info.get("extmetadata") or {}

        def meta_value(key: str) -> str:
            return _clean_html(str((meta.get(key) or {}).get("value") or ""))

        title = re.sub(r"^File:", "", page.get("title", "")).rsplit(".", 1)[0]
        results.append({
            "title": title.replace("_", " "),
            "thumbnail": thumb,
            "image": info.get("url") or thumb,
            "source_page": info.get("descriptionurl") or "",
            "license": meta_value("LicenseShortName"),
            "attribution": meta_value("Artist"),
            "provider": "Wikimedia Commons",
        })
        if len(results) >= limit:
            break
    return results


def search_openverse(query: str, *, limit: int = 4, timeout: float = 6.0) -> list[dict]:
    """Openverse (Creative Commons) image search."""
    params = urllib.parse.urlencode({
        "q": query,
        "page_size": limit,
        "license_type": "all",
        "filter_dead": "false",
    })
    try:
        data = _get_json(f"{OPENVERSE_API}?{params}", timeout)
    except Exception:
        return []
    results: list[dict] = []
    for item in data.get("results") or []:
        thumb = item.get("thumbnail") or item.get("url")
        if not thumb:
            continue
        license_name = str(item.get("license") or "").upper()
        version = str(item.get("license_version") or "")
        results.append({
            "title": str(item.get("title") or "Untitled"),
            "thumbnail": thumb,
            "image": item.get("url") or thumb,
            "source_page": item.get("foreign_landing_url") or "",
            "license": (f"CC {license_name} {version}").strip(),
            "attribution": str(item.get("creator") or ""),
            "provider": "Openverse",
        })
        if len(results) >= limit:
            break
    return results


_QUERY_STOPWORDS = frozenset({
    "show", "me", "picture", "pictures", "image", "images", "photo",
    "photos", "of", "the", "a", "an", "and", "what", "does", "do",
    "look", "looks", "like", "please", "zeige", "mir", "bilder",
    "bild", "foto", "fotos", "von", "der", "die", "das", "und",
    "wie", "sieht", "aus",
})


def clean_image_query(question: str) -> str:
    """Strip request phrasing so source search gets the subject only.

    "Show me pictures of Berlin and the Brandenburg Gate" searches
    Commons poorly; "Berlin Brandenburg Gate" returns results.
    """
    words = re.findall(r"[A-Za-zÄÖÜäöüß0-9-]+", str(question))
    kept = [w for w in words if w.lower() not in _QUERY_STOPWORDS]
    return " ".join(kept)[:200] or " ".join(words)[:200]


def search_images(
    query: str, *, limit: int = 4, timeout: float = 3.0
) -> list[dict]:
    """Commons + Openverse in parallel, bounded wait. Never raises.

    Both providers are queried at once and the caller waits at most
    ``timeout`` seconds, so image lookup stays fast and can never
    block the text answer for long.
    """
    from concurrent.futures import ThreadPoolExecutor

    query = clean_image_query(query)
    if not query:
        return []
    executor = ThreadPoolExecutor(max_workers=2)
    futures = [
        executor.submit(search_commons, query, limit=limit, timeout=timeout),
        executor.submit(search_openverse, query, limit=limit, timeout=timeout),
    ]
    results: list[dict] = []
    seen: set[str] = set()
    for future in futures:
        try:
            items = future.result(timeout=timeout + 0.5)
        except Exception:
            items = []
        for item in items:
            if item["thumbnail"] not in seen:
                seen.add(item["thumbnail"])
                results.append(item)
        if len(results) >= limit:
            break  # Commons filled the gallery; don't wait on Openverse
    executor.shutdown(wait=False)
    return filter_relevant(results, query, limit)


def filter_relevant(results, query, limit=4):
    """Drop images whose title shares no word with the query.

    Screenshot bug: unrelated Openverse results (feet, Lego, hi-fi)
    for a generic prompt. Keep only title-overlapping results when
    any exist; otherwise return none rather than irrelevant cards.
    """
    tokens = {w for w in re.findall(r"[a-z0-9]+", query.lower())
              if len(w) > 2 and w not in _QUERY_STOPWORDS}
    if not tokens:
        return results[:limit]
    scored = []
    for item in results:
        title = set(re.findall(r"[a-z0-9]+",
                               str(item.get("title") or "").lower()))
        score = len(tokens & title)
        if score:
            scored.append((score, item))
    scored.sort(key=lambda pair: -pair[0])
    return [item for _score, item in scored[:limit]]
