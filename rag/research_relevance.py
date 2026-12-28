"""v15.8 research relevance: query understanding + evidence filtering.

The v15.7 visuals searched Wikipedia with the raw user prompt
("research compare UPI alternatives in India") and dumped every
snippet back, so loosely-related pages (Tripura, pride parades,
the FGM-148 Javelin) appeared as "evidence".  This module fixes
the pipeline deterministically, with no model required:

1. ``understand_query`` strips command words ("research",
   "compare", "please tell me"), detects intent (compare /
   alternatives / rank / latest / explain), extracts key terms,
   must-have entities (acronyms, capitalised names, numbers) and
   builds focused subqueries, including known related entities
   for common domains (UPI -> IMPS/NEFT/RTGS/RuPay/Bharat Connect).
2. ``score_source`` rates a candidate 0..1 by key-term coverage
   in title/snippet, exact-phrase and must-entity hits, related
   terms, and a penalty when only a generic place/topic word
   matches.  ``filter_sources`` keeps only sources at/above the
   threshold, dedupes by URL/title/near-identical snippet and
   caps repeats per domain.
3. ``synthesize`` writes a structured answer from the *kept*
   evidence only: direct answer, comparison/ranking table for
   compare-style intents (one row per relevant source/option,
   one short evidence sentence each, cited), key points,
   uncertainty.  It never dumps raw snippets.  With too little
   relevant evidence it says so honestly instead of padding.
"""

from __future__ import annotations

import re
import urllib.parse

from .languages import research_abstention
from .scope import split_multipart
from dataclasses import dataclass, field

__all__ = [
    "QueryInfo", "understand_query", "score_source",
    "filter_sources", "synthesize", "RELEVANCE_THRESHOLD",
]

RELEVANCE_THRESHOLD = 0.34
MAX_PER_DOMAIN = 8

_COMMAND_WORDS = {
    "research", "compare", "comparison", "investigate", "analyse",
    "analyze", "analysis", "deep", "dive", "please", "tell", "me",
    "give", "show", "find", "search", "look", "up", "about",
    "explain", "describe", "discuss", "summarise", "summarize",
    "summary", "detail", "details", "detailed", "information",
    "info", "know", "want", "need", "can", "you", "could", "would",
    "i", "we", "the", "a", "an", "of", "for", "to", "in", "on",
    "at", "by", "with", "and", "or", "is", "are", "was", "were",
    "what", "which", "who", "whom", "when", "where", "why", "how",
    "do", "does", "did", "should", "will", "would", "there",
    "their", "its", "it", "this", "that", "these", "those",
    "versus", "vs", "between", "among", "rank", "ranking",
    "ranked", "best", "top", "good", "better", "options",
    "option", "alternatives", "alternative", "latest", "current",
    "recent", "news", "update", "updates", "today", "now",
    "pros", "cons", "advantages", "disadvantages", "difference",
    "differences", "different", "similar", "like", "such",
}
# Words too generic to prove relevance on their own.
_GENERIC = {
    "india", "indian", "world", "people", "history", "list",
    "system", "systems", "service", "services", "company",
    "companies", "technology", "online", "digital", "new",
    "first", "known", "used", "using", "use", "uses",
}
# Known related entities so "alternatives to X" searches for the
# actual alternatives, not just pages mentioning X.  Keys are
# lowercase trigger terms; values are (related terms, subqueries).
_RELATED = {
    "upi": (["imps", "neft", "rtgs", "rupay", "bharat connect",
             "aeps", "payment", "payments", "npci", "bank transfer",
             "card", "wallet"],
            ["IMPS instant payment India",
             "NEFT RTGS bank transfer India",
             "RuPay card payment India",
             "Bharat Connect bill payment India"]),
    "payment": (["upi", "imps", "neft", "rtgs", "rupay", "card",
                 "wallet", "bank"],
                ["digital payment systems India UPI IMPS NEFT"]),
    "whatsapp": (["signal", "telegram", "messaging", "encryption"],
                 ["Signal messaging app", "Telegram messaging app"]),
    "chatgpt": (["gemini", "claude", "llama", "chatbot", "llm"],
                ["Google Gemini chatbot", "Claude AI chatbot"]),
    "python": (["programming", "language", "code"],
               ["Python programming language"]),
    "solar": (["photovoltaic", "panel", "energy", "electricity"],
              ["solar panel photovoltaic electricity"]),
    "electric vehicle": (["ev", "battery", "charging", "tesla"],
                         ["electric vehicle battery charging"]),
    "ev": (["electric vehicle", "battery", "charging"],
           ["electric vehicle battery charging"]),
    "ai": (["artificial intelligence", "machine learning", "model"],
           ["artificial intelligence machine learning"]),
    "cricket": (["ipl", "batting", "bowling", "wicket"],
                ["cricket IPL India"]),
    "berlin": (["germany", "german", "transport", "rent"],
               ["Berlin Germany transport"]),
    "visa": (["permit", "immigration", "residence", "embassy"],
             ["residence permit visa Germany"]),
    "job": (["employment", "career", "hiring", "salary"],
            ["employment jobs Berlin Germany"]),
    "startup": (["founder", "funding", "market", "revenue"],
                ["startup founder funding market"]),
}
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]*", re.I)
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,9}\b")
_CAP_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b")


def _stem(word: str) -> str:
    w = word.lower().strip(".-")
    for suf in ("ing", "edly", "edly", "ies", "es", "ed", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN_RE.findall(str(text or ""))]


@dataclass
class QueryInfo:
    raw: str
    topic: str
    intent: str  # compare|alternatives|rank|latest|explain
    key_terms: list[str] = field(default_factory=list)
    must_terms: list[str] = field(default_factory=list)
    related_terms: list[str] = field(default_factory=list)
    specific_related: list[str] = field(default_factory=list)
    display_topic: str = ""
    subqueries: list[str] = field(default_factory=list)
    parts: list[str] = field(default_factory=list)


def understand_query(question: str) -> QueryInfo:
    raw = " ".join(str(question or "").split()).strip(" ?")
    low = raw.lower()
    if any(w in low for w in ("alternative", "instead of",
                              "replacement", "substitute")):
        intent = "alternatives"
    elif any(w in low for w in ("rank", "best", "top ", "which is better")):
        intent = "rank"
    elif any(w in low for w in ("compare", " vs", "versus",
                                "difference between")):
        intent = "compare"
    elif any(w in low for w in ("latest", "current", "news",
                                "recent", "today", "update")):
        intent = "latest"
    else:
        intent = "explain"

    words = _TOKEN_RE.findall(raw)
    topic_words = [w for w in words
                   if w.lower() not in _COMMAND_WORDS]
    topic = " ".join(topic_words).strip() or raw
    key_terms: list[str] = []
    for w in topic_words:
        s = _stem(w)
        if s not in key_terms and len(s) > 1:
            key_terms.append(s)
    must: list[str] = []
    for m in _ACRONYM_RE.findall(raw) + _CAP_RE.findall(raw):
        for part in m.split():
            s = _stem(part)
            if s not in must and part.lower() not in _COMMAND_WORDS:
                must.append(s)
    # First key term is usually the subject; keep it must-have
    # only when it is not generic (e.g. "upi", not "india").
    related: list[str] = []
    specific: list[str] = []
    extra_subs: list[str] = []
    for trigger, (rel, subs) in _RELATED.items():
        if trigger in low:
            for r in rel:
                for tok in _tokens(r):
                    if tok not in related:
                        related.append(tok)
                # Multiword / acronym entities are specific
                # alternatives; single generic words are not.
                if r.lower() not in _GENERIC and r.lower() not in ("card","bank","payment","payments","wallet","transfer","connect","npci","bank transfer"):
                    toks = _tokens(r)
                    # First token only for multiword entities
                    # ("Bharat Connect" -> bharat).
                    if toks and toks[0] not in specific:
                        specific.append(toks[0])
            extra_subs.extend(subs)
    subqueries: list[str] = []
    def add(q: str) -> None:
        q = " ".join(q.split()).strip()
        if q and q.lower() not in {s.lower() for s in subqueries}:
            subqueries.append(q)
    parts = split_multipart(raw)
    if len(parts) > 1:
        # One focused subquery per sub-question, so each part
        # gets its own relevant sources (capital / Taj Mahal),
        # not one blended query that matches neither well.
        for part in parts:
            add(" ".join(
                w for w in _TOKEN_RE.findall(part)
                if w.lower() not in _COMMAND_WORDS))
    add(topic)
    if intent in ("alternatives", "compare", "rank"):
        add(topic + " alternatives comparison")
    add(" ".join(topic_words[:4]))
    for s in extra_subs:
        add(s)
    return QueryInfo(raw=raw, topic=topic, intent=intent,
                     key_terms=key_terms, must_terms=must,
                     related_terms=related,
                     specific_related=specific,
                     display_topic=" ".join(
                         w for w in words
                         if w.lower() not in (
                             "research", "compare", "please", "tell", "me",
                             "investigate", "deep", "dive")) or topic,
                     subqueries=subqueries[:6], parts=parts)


def score_source(info: QueryInfo, source: dict) -> float:
    if len(info.parts) > 1:
        # Multi-part ask: a source answering ONE part well is
        # relevant.  Scoring it against the blended question
        # (capital + Taj Mahal) filtered out both real sources.
        return max(score_source(understand_query(part), source)
                   for part in info.parts)
    title = str(source.get("title") or "")
    snippet = str(source.get("snippet") or "")
    title_tokens = set(_tokens(title))
    body_tokens = set(_tokens(title + " " + snippet))
    if not info.key_terms:
        return 0.0
    # Weighted coverage: generic words count little, subject
    # terms count full; title hits count double.
    total = hit = 0.0
    non_generic_hit = False
    for term in info.key_terms:
        weight = 0.25 if term in _GENERIC else 1.0
        if term in ("india", "germany", "berlin", "delhi",
                    "mumbai", "hyderabad", "bangalore"):
            weight = 0.6
        total += weight
        if term in title_tokens:
            hit += weight * 1.0
            if term not in _GENERIC:
                non_generic_hit = True
        elif term in body_tokens:
            hit += weight * 0.75
            if term not in _GENERIC:
                non_generic_hit = True
    score = 0.62 * (hit / total if total else 0.0)
    # Exact topic phrase in title/snippet.
    phrase = " ".join(info.topic.lower().split()[:3])
    if len(phrase) > 5 and phrase in (title + " " + snippet).lower():
        score += 0.14
    # Must-have entities (acronyms / proper names).
    if info.must_terms:
        present = [t for t in info.must_terms if t in body_tokens]
        score += 0.18 * (len(present) / len(info.must_terms))
        if not present and not any(
                t in body_tokens for t in info.related_terms):
            score -= 0.22
    # Related-entity evidence (the actual alternatives).
    rel_hit = [t for t in info.related_terms if t in body_tokens]
    if rel_hit:
        score += min(0.22, 0.08 * len(rel_hit))
        if any(t in title_tokens for t in info.related_terms):
            score += 0.10
    if not non_generic_hit and not rel_hit:
        score -= 0.25  # only "India"/"history"-style matches
    # A named alternative in the title (IMPS, RuPay, Bharat
    # Connect...) is exactly what alternatives/compare asks for.
    title_list = _tokens(title)
    acronym_hit = any(
        f"({t.upper()})" in (title + " " + snippet).upper()
        for t in info.specific_related if len(t) <= 5)
    if (title_list and title_list[0] in info.specific_related) \
            or acronym_hit:
        score += 0.28
    # Disambiguation / list pages are not evidence.
    low_snip = snippet.lower()
    if "may refer to" in low_snip or "most commonly refers" in low_snip:
        score -= 0.45
    if title.lower().startswith("list of"):
        score -= 0.18
    return max(0.0, min(1.0, round(score, 4)))


def filter_sources(info: QueryInfo, sources,
                   threshold: float = RELEVANCE_THRESHOLD,
                   limit: int = 8) -> list[dict]:
    scored = []
    for src in sources or []:
        if not isinstance(src, dict) or not src.get("url"):
            continue
        s = score_source(info, src)
        if s >= threshold:
            scored.append((s, dict(src, relevance=s)))
    scored.sort(key=lambda p: -p[0])
    # Diversify: five near-identical pages about the subject
    # itself must not crowd out the actual alternatives.
    diversified, pool = [], list(scored)
    while pool:
        def adjusted(item):
            s0, src = item
            toks = set(_tokens(src.get("title") or ""))
            overlap = 0.0
            for _, chosen in diversified:
                ct = set(_tokens(chosen.get("title") or ""))
                if toks and ct:
                    overlap = max(overlap,
                                  len(toks & ct) / len(toks | ct))
            bonus = 0.0
            title_toks = _tokens(src.get("title") or "")
            if info.intent in ("alternatives", "compare", "rank") \
                    and title_toks \
                    and title_toks[0] in info.specific_related:
                bonus = 0.06
            return s0 - 0.35 * overlap + bonus
        best = max(pool, key=adjusted)
        diversified.append(best)
        pool.remove(best)
    scored = diversified
    out, seen_url, seen_title, seen_snip = [], set(), set(), set()
    per_domain: dict[str, int] = {}
    for _, src in scored:
        url = str(src["url"]).rstrip("/").lower()
        title = " ".join(str(src.get("title") or "").lower().split())
        snip = " ".join(str(src.get("snippet") or "").lower()
                        .split())[:120]
        domain = (urllib.parse.urlparse(str(src["url"])).hostname
                  or str(src.get("source") or "")).lower()
        if url in seen_url or (title and title in seen_title):
            continue
        if snip and snip in seen_snip:
            continue
        if per_domain.get(domain, 0) >= MAX_PER_DOMAIN:
            continue
        seen_url.add(url)
        if title:
            seen_title.add(title)
        if snip:
            seen_snip.add(snip)
        per_domain[domain] = per_domain.get(domain, 0) + 1
        out.append(src)
        if len(out) >= limit:
            break
    for i, src in enumerate(out, start=1):
        src["number"] = i
    return out


def _evidence_sentence(info: QueryInfo, source: dict) -> str:
    """Shortest relevant sentence from the snippet, trimmed.

    Extractive but selective: one sentence, <=180 chars, chosen
    by key/related term overlap -- not a snippet dump.
    """
    text = " ".join(str(source.get("snippet") or "").split())
    if not text:
        return str(source.get("title") or "Relevant source")
    sentences = re.split(r"(?<=[.!?])\s+", text)
    terms = set(info.key_terms) | set(info.related_terms)

    def rank(sent: str) -> int:
        return len(terms & set(_tokens(sent)))
    best = max(sentences, key=rank) if sentences else text
    if len(best) > 180:
        best = best[:180].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return best


def _direct_part_answers(info: QueryInfo,
                         sources: list[dict]) -> list[str | None]:
    """Best cited evidence sentence per sub-question, or None.

    Direct-answer-first guard: a multi-part factual ask leads
    with one cited sentence answering each part, extracted from
    the kept sources -- never a snippet dump, never invented.
    A part with no sentence covering at least half its topic
    terms returns None so the caller can say so honestly.
    """
    out: list[str | None] = []
    for part in info.parts:
        terms = {t for t in _tokens(part)
                 if t not in _COMMAND_WORDS and len(t) > 2}
        best, best_score, best_idx = None, 0, 0
        for idx, src in enumerate(sources, start=1):
            text = " ".join(str(src.get("snippet") or "").split())
            for sent in re.split(r"(?<=[.!?])\s+", text):
                if not sent.strip():
                    continue
                score = len(terms & set(_tokens(sent)))
                if score > best_score:
                    best, best_score, best_idx = sent.strip(), score, idx
        need = max(1, (len(terms) + 1) // 2)
        if best is None or best_score < need:
            out.append(None)
        else:
            if len(best) > 240:
                best = best[:240].rsplit(" ", 1)[0].rstrip(",;:") + "\u2026"
            out.append(f"{best.rstrip('.')} [{best_idx}].")
    return out


def synthesize(info: QueryInfo, sources: list[dict],
               language: str = "en",
               language_script: str | None = None) -> str:
    """Structured answer from relevant evidence only.

    With too little relevant evidence the abstention is written
    in the reply language/script (romanized Telugu stays
    romanized); evidence rows keep source titles/snippets as-is.
    """
    topic = info.display_topic or info.topic or info.raw
    if len(sources) < 2:
        return research_abstention(
            language, language_script, topic, len(sources))
    lines = ["**Answer**"]
    if len(info.parts) > 1 and info.intent not in (
            "compare", "alternatives", "rank"):
        direct = _direct_part_answers(info, sources)
        for part, sentence in zip(info.parts, direct):
            if sentence:
                lines.append(sentence)
            else:
                lines.append(
                    f"The sources I checked do not cover: {part}")
        lines.append("")
        lines.append("**Evidence**")
        for i, src in enumerate(sources, start=1):
            name = str(src.get("title") or "Source")
            lines.append(
                f"- **{name}** \u2014 {_evidence_sentence(info, src)} [{i}]")
    elif info.intent in ("compare", "alternatives", "rank"):
        lines.append(
            f"Here is a comparison for **{topic}**, built only "
            f"from {len(sources)} relevant sources I checked. "
            "Rows are ranked by how directly the evidence fits "
            "your question — check the cited source before "
            "deciding, as prices and availability change.")
        lines += ["", "| Rank | Option / source | What the evidence says |",
                  "|---|---|---|"]
        for i, src in enumerate(sources, start=1):
            name = str(src.get("title") or "Source").replace("|", "/")
            ev = _evidence_sentence(info, src).replace("|", "/")
            lines.append(f"| {i} | **{name}** | {ev} [{i}] |")
        lines += ["", "**How to choose**",
                  "- Prefer the option whose cited evidence matches "
                  "your exact use case, place and budget.",
                  "- Where two rows look similar, open both cited "
                  "sources and compare fees, limits and support."]
    else:
        lines.append(
            f"Based on {len(sources)} relevant sources about "
            f"**{topic}**:")
        lines.append("")
        for i, src in enumerate(sources, start=1):
            name = str(src.get("title") or "Source")
            lines.append(
                f"- **{name}** — {_evidence_sentence(info, src)} [{i}]")
    if not (len(info.parts) > 1 and info.intent not in (
            "compare", "alternatives", "rank")):
        lines += ["", "**Evidence**"]
    lines += ["Only sources passing the relevance check for your "
              "question are cited above; unrelated search results "
              "were filtered out.",
              "", "**Contradictions & uncertainty**",
              "Time-sensitive details (prices, limits, dates) may "
              "have changed since these sources were published.",
              "", "**What to verify next**",
              "1. Open the top cited sources for current figures.",
              "2. Cross-check any decision-critical claim against "
              "a primary/official source."]
    return "\n".join(lines)
