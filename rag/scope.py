"""v15.9 accuracy-only scope guard.

User correction (2026-12-27): "give accurate responses only not
any extra other info which is not related to user prompt".
Deterministic, no model call:

- ``SCOPE_PROMPT`` tells the model: answer only what was asked,
  depth proportional to the question, no unsolicited example /
  caveats / next-steps sections, say "I don't know" instead of
  padding, never invent facts/citations/numbers.
- ``scope_issues`` checks a finished answer against the prompt:
  explicit instruction violations (sentences/lines/words/only/
  no-headings/no-table/no-emoji), filler openers, repeated
  question, unsolicited boilerplate sections on simple
  questions, and paragraphs with zero topic overlap that
  introduce a new subject.
- ``prune_answer`` removes what can be removed safely (filler,
  unsolicited trailing sections, excess sentences/lines,
  headings/emoji when banned, JSON/code-only extraction,
  invalid research citation numbers).  Creative/conversation/
  code content is never paragraph-pruned.
"""

from __future__ import annotations

import re

from .instructions import extract_instructions

SCOPE_PROMPT = (
    " Accuracy and scope rules (highest priority): answer ONLY "
    "what the user asked — every sentence must serve their exact "
    "request. Do not add unrelated background, history, examples, "
    "caveats, next steps, follow-up offers or extra sections "
    "unless the user asked for them or they are material to a "
    "correct/safe answer. Match depth to the question: a simple "
    "factual question gets a short direct answer; detail only "
    "for complex, multi-part or explicitly detailed requests. "
    "Lead with the direct answer. If you are unsure or lack "
    "evidence, say so plainly instead of guessing or padding. "
    "Never invent facts, numbers, dates, prices, URLs or "
    "citations; copy given numbers exactly and recompute derived "
    "ones. Before sending, silently re-read the prompt and "
    "delete anything that does not answer it."
)

_STOP = {
    "what", "which", "when", "where", "why", "how", "who", "whom",
    "the", "a", "an", "is", "are", "was", "were", "do", "does",
    "did", "can", "could", "would", "should", "please", "tell",
    "me", "give", "show", "explain", "describe", "about", "for",
    "with", "and", "or", "of", "to", "in", "on", "at", "by",
    "this", "that", "it", "its", "i", "you", "we", "my", "your",
    "research", "compare", "comparison", "list", "name", "write",
    "make", "create", "find", "search", "know", "want", "need",
    "difference", "between", "versus", "vs", "best", "good",
}
# Sections the old detailed template forced into every answer.
_BOILERPLATE = re.compile(
    r"^\s*(?:#{1,4}\s*)?\*{0,2}(next steps?|practical next steps|"
    r"caveats?(?:\s*(?:&|and)\s*limits?)?|limits?|key points|"
    r"key takeaways?|example|for example|summary|conclusion|"
    r"final thoughts?|additional (?:info|information|notes?)|"
    r"extra (?:info|information)|background|history|"
    r"how to choose|what to verify next|"
    r"contradictions?\s*(?:&|and)\s*uncertainty|evidence)"
    r"\*{0,2}\s*:?\s*$", re.IGNORECASE | re.MULTILINE)
_FILLER = re.compile(
    r"^\s*(great question!?\s*|certainly!?\s*|of course!?\s*|"
    r"sure!?\s*|absolutely!?\s*|here(?:'s| is) (?:a |an |the )?"
    r"(?:detailed |complete |comprehensive )?"
    r"(?:answer|explanation|overview|breakdown)"
    r"(?:\s+(?:to|for|of)[^:\n]{0,60})?[:.]\s*)",
    re.IGNORECASE)
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
_EXEMPT_INTENTS = {"creative", "conversation", "greeting",
                   "thanks", "help", "clarify", "image_generate",
                   "writing", "follow_up"}


def _stem(word: str) -> str:
    w = word.lower().strip(".-")
    for suf in ("ing", "ies", "es", "ed", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def topic_terms(question: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.-]*",
                                         question or "")
            if w.lower() not in _STOP and len(w) > 2}


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip())
    return [p for p in parts if p.strip()]


_INTERROGATIVE = (r"(?:what|which|when|where|who|whom|why|how|"
                  r"is|are|was|were|did|does|do|can|could)")


def split_multipart(question: str) -> list[str]:
    """Split a multi-part factual question into sub-questions.

    Deterministic: splits on ``?`` boundaries, ``;`` and on
    ``and <interrogative>`` ("capital of India and when was the
    Taj Mahal built?" -> two parts).  A single question returns a
    one-item list; ordinary "X and Y" noun phrases never split.
    """
    q = " ".join(str(question or "").split()).strip()
    if not q:
        return []
    chunks: list[str] = []
    for piece in re.split(r"\?\s+", q):
        piece = piece.strip().strip("?").strip()
        if not piece:
            continue
        for sub in re.split(
                r";\s+|\s+and\s+(?=" + _INTERROGATIVE + r"\b)",
                piece, flags=re.IGNORECASE):
            sub = sub.strip().strip(",;").strip()
            if len(sub.split()) < 3:
                continue
            # Later fragments must look like questions; trailing
            # format instructions ("Reply with one word only")
            # are not sub-questions.
            if chunks and (not re.match(
                    _INTERROGATIVE + r"\b", sub, re.IGNORECASE)
                    or re.match(r"(?:do not|don't|never)\b", sub,
                                re.IGNORECASE)):
                continue
            chunks.append(sub[0].upper() + sub[1:] + "?")
    return chunks or [q]


def missing_parts(question: str, answer: str) -> list[str]:
    """Sub-questions whose topic terms never appear in the answer.

    Direct-answer-first guard for multi-part asks: every part must
    be addressed, not just the first (the old capital handler
    answered "New Delhi" and silently dropped the Taj Mahal part).
    """
    parts = split_multipart(question)
    if len(parts) < 2:
        return []
    answer_terms = {_stem(w) for w in
                    re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.-]*",
                               answer or "")}
    missing = []
    for part in parts:
        terms = topic_terms(part)
        # Capital-style parts are answered by the place name alone
        # ("New Delhi"), so one shared distinctive term is enough
        # only when the part is short; longer parts need two.
        need = 1 if len(terms) <= 2 else 2
        if len(terms & answer_terms) < min(need, len(terms)):
            missing.append(part)
    return missing


def is_simple_question(question: str) -> bool:
    """Single-aspect factual question: short answer expected."""
    q = (question or "").strip()
    ins = extract_instructions(q)
    if ins.length == "detailed" or ins.count:
        return False
    if q.count("?") > 1 or len(q.split()) > 18:
        return False
    if re.search(r"\b(compare|difference|pros and cons|step by step|"
                 r"in detail|detailed|explain|how does|how do|why|"
                 r"list|top \d+|rank|alternatives|research|how many|"
                 r"how much|hours|rules?|visa|permit|tax|salary)\b",
                 q, re.IGNORECASE):
        return False
    return True


def _asked_for(question: str, section: str) -> bool:
    q = (question or "").lower()
    s = section.lower()
    if "example" in s:
        return "example" in q
    if "next step" in s:
        return bool(re.search(r"next step|what should i do|"
                              r"how (?:do|can) i (?:start|apply)", q))
    if "caveat" in s or "limit" in s or "uncertainty" in s:
        return bool(re.search(r"caveat|limit|risk|downside|cons\b", q))
    if "background" in s or "history" in s:
        return bool(re.search(r"background|history|origin", q))
    if "summary" in s or "conclusion" in s:
        return bool(re.search(r"summar|conclu", q))
    if "evidence" in s or "verify" in s or "choose" in s:
        return bool(re.search(r"research|compare|evidence|source|"
                              r"verify|choose|alternatives|rank", q))
    return False


def scope_issues(question: str, answer: str,
                 intent: str = "general") -> list[str]:
    text = (answer or "").strip()
    if not text:
        return ["Answer is empty"]
    ins = extract_instructions(question)
    issues: list[str] = []
    plain = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    if ins.sentences and len(_sentences(plain)) > ins.sentences:
        issues.append(
            f"User asked for {ins.sentences} sentence(s), answer "
            f"has {len(_sentences(plain))}")
    if ins.lines and len([ln for ln in text.splitlines()
                          if ln.strip()]) > ins.lines:
        issues.append(f"User asked for {ins.lines} line(s), "
                      "answer has more")
    if ins.words and len(plain.split()) > ins.words * 1.3 + 5:
        issues.append(f"User asked for about {ins.words} words, "
                      f"answer has {len(plain.split())}")
    if ins.no_headings and re.search(r"^\s*#{1,4}\s", text,
                                     re.MULTILINE):
        issues.append("User said no headings, answer has headings")
    if ins.no_table and re.search(r"^\s*\|.+\|\s*$", text,
                                  re.MULTILINE):
        issues.append("User said no table, answer has a table")
    if ins.no_emoji and _EMOJI_RE.search(text):
        issues.append("User said no emojis, answer has emojis")
    if ins.no_examples and re.search(r"\bfor example\b|\be\.g\.",
                                     text, re.IGNORECASE):
        issues.append("User said no examples, answer gives one")
    if _FILLER.match(text):
        issues.append("Answer opens with filler instead of the "
                      "direct answer")
    # Multi-part guard: every sub-question must be addressed.
    for part in missing_parts(question, text):
        issues.append(f"Multi-part question part not addressed: "
                      f"\"{part}\"")
    if intent in _EXEMPT_INTENTS:
        return list(dict.fromkeys(issues))
    # Unsolicited boilerplate sections on a simple question.
    if is_simple_question(question):
        for m in _BOILERPLATE.finditer(text):
            if not _asked_for(question, m.group(1)):
                issues.append(
                    f"Unsolicited '{m.group(1)}' section not "
                    "asked for")
                break
        if len(plain.split()) > 220:
            issues.append(
                "Simple question answered with "
                f"{len(plain.split())} words of extra detail")
    # Off-topic paragraphs: long prose paragraph sharing no
    # topic term with the question (code/tables/lists exempt).
    terms = topic_terms(question)
    if terms and intent not in ("coding",):
        for para in re.split(r"\n\s*\n", plain):
            p = para.strip()
            if len(p.split()) < 25 or p.startswith(("|", "-", "*",
                                                    "#", ">")):
                continue
            if re.match(r"^\d+[.)]\s", p):
                continue
            pterms = {_stem(w) for w in
                      re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.-]*", p)}
            if not (terms & pterms):
                issues.append(
                    "Paragraph unrelated to the prompt: "
                    f"\"{p[:70]}...\"")
                break
    return list(dict.fromkeys(issues))


def prune_answer(question: str, answer: str,
                 intent: str = "general",
                 max_citation: int | None = None) -> str:
    """Remove safely-removable extra info; never invent content."""
    text = (answer or "").strip()
    if not text:
        return text
    ins = extract_instructions(question)
    # Format-only extractions.
    if ins.format == "code_only":
        blocks = re.findall(r"```.*?```", text, re.DOTALL)
        if blocks:
            return "\n\n".join(blocks)
    if ins.format == "json":
        start = min([i for i in (text.find("{"), text.find("["))
                     if i >= 0], default=-1)
        end = max(text.rfind("}"), text.rfind("]"))
        if start >= 0 and end > start:
            text = text[start:end + 1]
    text = _FILLER.sub("", text, count=1).strip()
    if ins.no_emoji:
        text = _EMOJI_RE.sub("", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
    if ins.no_headings:
        text = re.sub(r"^\s*#{1,4}\s+", "", text, flags=re.MULTILINE)
    if intent not in _EXEMPT_INTENTS and is_simple_question(question):
        # Drop unsolicited boilerplate section and everything
        # after it (they are trailing template sections).
        for m in _BOILERPLATE.finditer(text):
            if not _asked_for(question, m.group(1)) \
                    and m.start() > 0:
                text = text[:m.start()].rstrip()
                break
    if ins.sentences and "```" not in text:
        sents = _sentences(text)
        if len(sents) > ins.sentences:
            text = " ".join(sents[:ins.sentences])
    if ins.lines:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) > ins.lines:
            text = "\n".join(lines[:ins.lines])
    if max_citation is not None:
        # Citation numbers beyond the real source list are
        # fabricated references — strip the marker, keep text.
        def _fix(m):
            return m.group(0) if int(m.group(1)) <= max_citation \
                else ""
        text = re.sub(r"\[(\d{1,3})\]", _fix, text)
        text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()
