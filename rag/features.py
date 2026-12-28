"""WiseNtry unique features: pure, deterministic helpers.

Truth Score / Trust Panel, Document X-Ray, CV-to-Job Match,
Indian-language detection (delegated to rag/languages.py), Exam
Mode cards, Agent Team poster copy, answer export (Markdown / PDF /
share card) and WhatsApp webhook parsing. Everything here is
extractive / heuristic and honest about it — AI enhancement
happens in rag/web.py only when a server AI provider is
configured, and these helpers are the always-available fallback.
"""

from __future__ import annotations

import re
from collections import Counter

# ------------------------------------------------------------------
# 4. Languages: English, German + Indian languages (v9)
# ------------------------------------------------------------------
from .languages import detect_language  # noqa: F401  (re-export)


# ------------------------------------------------------------------
# 1. Truth Score
# ------------------------------------------------------------------
_NEGATION_PAIRS = [
    (r"\bis\b", r"\bis not\b"), (r"\bcan\b", r"\bcannot\b|\bcan'?t\b"),
    (r"\ballowed\b", r"\bnot allowed\b"),
    (r"\brequired\b", r"\bnot required\b"),
    (r"\balways\b", r"\bnever\b"), (r"\bfree\b", r"\bnot free\b"),
]


def truth_score(*, mode: str, confidence: float, citations: list,
                abstained: bool, answer: str = "",
                sources_used: list | None = None,
                verification: dict | None = None) -> dict:
    """Honest trust breakdown (v14) — labels and evidence counts.

    No fabricated percentages: ``score``/``grounded_pct`` are None
    (kept as keys for API compatibility).  Factual correctness,
    grounding, relevance, instruction compliance, language/script
    and routing confidence are separate metrics.  Zero grounding
    means "no documents used", never "wrong".  Retrieval
    ``confidence`` is reported as what it is — a retrieval-match
    signal, not a truth probability.
    """
    citations = citations or []
    sources = set()
    for c in citations:
        if not isinstance(c, dict):
            continue
        url = str(c.get("url") or "")
        title = str(c.get("title") or "")
        source = str(c.get("source") or "")
        if url.startswith(("http://", "https://")):
            sources.add(title or source or "Web source")
        elif c.get("kind") == "user_document" and (title or source):
            sources.add(title or source)
    if sources_used:
        for label in sources_used:
            if label in ("Sources checked", "Your documents",
                         "Online sources"):
                sources.add(label)
    if citations and not sources:
        sources = {"Sources checked"}
    sources = sorted(sources)
    contradictions = []
    lowered = (answer or "").lower()
    for positive, negative in _NEGATION_PAIRS:
        if re.search(positive, lowered) and re.search(negative, lowered):
            contradictions.append(
                "Contains both a claim and its negation — "
                "check the cited sources.")
    sentences = [x for x in re.split(r"[.!?]+", answer or "")
                 if len(x.strip()) > 12]
    checks = (verification or {}).get("checks") or {}

    def metric(name, fallback_status, fallback_detail):
        check = checks.get(name) or {}
        return {"status": check.get("status", fallback_status),
                "detail": check.get("detail", fallback_detail)}

    if abstained:
        verdict = "Honest abstention — no evidence, no guess"
        grounding = {"status": "unknown",
                     "detail": "Abstained — no evidence claimed"}
        factual = {"status": "pass",
                   "detail": "Abstention instead of guessing"}
    elif citations:
        verdict = f"Cited evidence attached ({len(citations)} citation(s))"
        grounding = {"status": "pass",
                     "detail": f"{len(citations)} cited source(s) "
                               f"actually retrieved"}
        factual = {"status": "unknown",
                   "detail": "Supported by cited sources; not "
                             "independently fact-checked"}
    elif mode in ("ai", "llm", "extractive"):
        verdict = "Document mode but no citations attached"
        grounding = {"status": "fail",
                     "detail": "No citations attached to a "
                               "document-mode answer"}
        factual = {"status": "unknown",
                   "detail": "Not independently verified"}
    elif mode == "image":
        verdict = "Generated image — visual, not a factual claim"
        grounding = {"status": "unknown",
                     "detail": "No documents used for an image"}
        factual = {"status": "unknown",
                   "detail": "Visual output, not a factual claim"}
    else:
        verdict = "General answer — no documents used"
        grounding = {"status": "unknown",
                     "detail": "No documents used; that does not "
                               "mean the answer is wrong"}
        factual = {"status": "unknown",
                   "detail": "Not independently verified"}
    metrics = {
        "factual_correctness": metric(
            "factual", factual["status"], factual["detail"]),
        "grounding": metric(
            "grounding", grounding["status"], grounding["detail"]),
        "relevance": metric(
            "relevance", "unknown",
            "Relevance not automatically confirmed"),
        "instruction_compliance": metric(
            "instruction", "unknown",
            "No special instruction checked"),
        "language": metric(
            "language", "unknown", "Language not checked"),
        "script": metric("script", "unknown", "Script not checked"),
        "context": metric(
            "context", "pass", "No correction in this turn"),
    }
    return {
        # Deprecated fabricated percentages: always None in v14.
        "score": None,
        "grounded_pct": None,
        "metrics": metrics,
        "retrieval_confidence": round(
            max(0.0, min(1.0, float(confidence or 0))), 4),
        "sources": sources,
        "source_count": len(sources),
        "citation_count": len(citations),
        "claims": len(sentences),
        "contradictions": contradictions,
        "abstained": bool(abstained),
        "verdict": verdict,
        "method": "evidence counts + verification checks; no "
                  "fabricated truth percentage; retrieval "
                  "confidence is a match signal, not truth",
    }


# ------------------------------------------------------------------
# 2. Document X-Ray
# ------------------------------------------------------------------
_DATE_RE = re.compile(
    r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
    r"\s+\d{1,2},?\s+\d{4}\b", re.I)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_MONEY_RE = re.compile(r"(?:€|\$|₹|EUR|USD|INR)\s?\d[\d,.]*")
_RISK_WORDS = ("deadline", "penalty", "fee", "fine", "expires",
               "expiry", "must", "required", "obligation", "liable",
               "termination", "notice period", "overdue", "warning")
_STOP = frozenset(
    "the a an and or of to in is are was were for with on at by "
    "this that it as be from der die das und ist ein eine mit für "
    "von zu den im am".split())


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [p.strip() for p in parts if len(p.strip()) > 25]


def _top_sentences(text: str, limit: int = 4) -> list[str]:
    sentences = _sentences(text)
    if len(sentences) <= limit:
        return sentences
    freq = Counter(
        w for w in re.findall(r"[a-zäöüß]{3,}", text.lower())
        if w not in _STOP)
    scored = sorted(
        sentences,
        key=lambda s: sum(freq[w] for w in
                          re.findall(r"[a-zäöüß]{3,}", s.lower())),
        reverse=True)
    chosen = scored[:limit]
    return [s for s in sentences if s in chosen]


def document_xray(title: str, text: str) -> dict:
    """Summary, risks/missing, dates/entities, answerable questions."""
    text = (text or "")[:200_000]
    lowered = text.lower()
    dates = sorted(set(_DATE_RE.findall(text)))[:20]
    entities = sorted(set(_EMAIL_RE.findall(text)))[:10]
    money = sorted(set(_MONEY_RE.findall(text)))[:10]
    proper = Counter(re.findall(
        r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?\b", text))
    entities += [name for name, n in proper.most_common(12)
                 if n >= 2 and name.lower() not in _STOP][:8]
    risks = [s for s in _sentences(text)
             if any(w in s.lower() for w in _RISK_WORDS)][:6]
    missing = []
    checks = {
        "a date": bool(dates),
        "contact details (email/phone)": bool(
            entities and _EMAIL_RE.search(text))
            or bool(re.search(r"\+?\d[\d\s/-]{7,}\d", text)),
        "a signature/name block": any(
            w in lowered for w in ("signature", "signed", "regards")),
        "amounts/prices": bool(money),
    }
    for label, present in checks.items():
        if not present:
            missing.append(f"No {label} found in the document.")
    headings = [ln.strip("# ").strip() for ln in text.splitlines()
                if ln.strip().startswith("#") and len(ln.strip()) > 3][:6]
    questions = [f"What does the document say about {h}?"
                 for h in headings]
    if dates:
        questions.append("What are the important dates and deadlines?")
    if risks:
        questions.append("What are the risks, fees or obligations?")
    if money:
        questions.append("What amounts or prices are mentioned?")
    questions.append(f"Summarise {title or 'this document'} in 5 bullets.")
    return {
        "title": title or "Document",
        "characters": len(text),
        "summary": _top_sentences(text),
        "dates": dates,
        "entities": entities,
        "amounts": money,
        "risks": risks,
        "missing": missing,
        "answerable_questions": questions[:8],
        "method": "extractive (frequency summary + pattern scan)",
    }


# ------------------------------------------------------------------
# 3. CV-to-Job Match
# ------------------------------------------------------------------
_SKILLS = [
    "python", "sql", "excel", "power bi", "tableau", "pandas",
    "numpy", "machine learning", "deep learning", "nlp", "rag",
    "llm", "tensorflow", "pytorch", "scikit-learn", "statistics",
    "data analysis", "data visualization", "javascript",
    "typescript", "react", "next.js", "node.js", "java", "c++",
    "git", "github", "docker", "kubernetes", "aws", "azure", "gcp",
    "postgresql", "mysql", "mongodb", "rest api", "fastapi",
    "flask", "django", "html", "css", "figma", "agile", "scrum",
    "a/b testing", "etl", "spark", "hadoop", "linux", "german",
    "english", "communication", "teamwork", "project management",
]


def _skills_in(text: str) -> list[str]:
    lowered = f" {(text or '').lower()} "
    return [s for s in _SKILLS
            if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])",
                         lowered)]


def cv_job_match(cv_text: str, job_text: str) -> dict:
    """Match %, present/missing skills, rewrites, interview prep."""
    job_skills = _skills_in(job_text)
    cv_skills = _skills_in(cv_text)
    present = [s for s in job_skills if s in cv_skills]
    missing = [s for s in job_skills if s not in cv_skills]
    match_pct = round(100 * len(present) / len(job_skills)) \
        if job_skills else 0
    rewrites = []
    for line in (cv_text or "").splitlines():
        clean = line.strip(" -•\t")
        if len(clean) < 25:
            continue
        hit = [s for s in present if s in clean.lower()]
        if hit:
            rewrites.append({
                "original": clean[:220],
                "rewrite": (f"Delivered {hit[0]} work: "
                            f"{clean[0].lower()}{clean[1:]}"
                            " — add a metric (%, time, users) "
                            "to quantify impact.")[:320],
            })
        if len(rewrites) >= 4:
            break
    prep = [f"Tell me about your experience with {s}."
            for s in present[:4]]
    prep += [f"This role needs {s} — how would you get up to "
             f"speed in your first month?" for s in missing[:4]]
    prep.append("Why this company, and why this role?")
    return {
        "match_pct": match_pct,
        "job_skills": job_skills,
        "present_skills": present,
        "missing_skills": missing,
        "cv_skills": cv_skills,
        "bullet_rewrites": rewrites,
        "interview_prep": prep,
        "method": "skill-lexicon match (extractive fallback; "
                  "AI rewrite used when server AI is configured)",
    }


# ------------------------------------------------------------------
# 7. Exam Mode
# ------------------------------------------------------------------
def exam_cards(title: str, text: str, limit: int = 12) -> dict:
    """Flashcards (cloze) + multiple-choice quiz from a document."""
    sentences = _top_sentences(text, limit=limit)
    freq = Counter(
        w for w in re.findall(r"[a-zäöüß]{4,}", (text or "").lower())
        if w not in _STOP)
    keywords = [w for w, _ in freq.most_common(40)]
    cards, quiz = [], []
    for i, sentence in enumerate(sentences):
        words = [w for w in re.findall(r"[A-Za-zäöüß]{4,}", sentence)
                 if w.lower() in keywords]
        if not words:
            continue
        answer = max(words, key=lambda w: freq[w.lower()])
        cloze = re.sub(rf"\b{re.escape(answer)}\b", "_____",
                       sentence, count=1, flags=re.I)
        cards.append({"front": cloze, "back": answer,
                      "source_sentence": sentence})
        distractors = [k for k in keywords
                       if k != answer.lower()][:3]
        if len(distractors) == 3:
            options = distractors + [answer.lower()]
            # Deterministic shuffle by index so tests are stable.
            options = options[i % 4:] + options[:i % 4] \
                if i % 4 else options
            quiz.append({"question": cloze, "options": options,
                         "answer": answer.lower()})
        if len(cards) >= limit:
            break
    return {"title": title or "Exam", "flashcards": cards,
            "quiz": quiz,
            "method": "cloze deletion over key terms (extractive)"}


# ------------------------------------------------------------------
# 5. Agent Team poster copy (WiseNtry writes, VisionMind draws)
# ------------------------------------------------------------------
def poster_copy(topic: str, text: str = "") -> dict:
    topic = (topic or "WiseNtry AI").strip()[:120]
    points = _top_sentences(text, limit=3) if text else []
    if not points:
        points = [
            f"Discover {topic} — clear, honest, useful.",
            "Built by Lokesh Chamakuri for users worldwide.",
            "Try it today and see the difference.",
        ]
    return {
        "headline": topic.upper(),
        "subheadline": points[0][:140],
        "bullets": [p[:120] for p in points[1:3]] or points[:2],
        "image_prompt": (
            f"Professional poster background for '{topic}', "
            "dark modern design, purple accent, clean composition, "
            "no text, high quality"),
        "pipeline": ["WiseNtry-1B wrote the copy",
                     "VisionMind-1B generated the image"],
    }


# ------------------------------------------------------------------
# 8. WhatsApp webhook parsing (stub — setup documented in README)
# ------------------------------------------------------------------
def parse_whatsapp_payload(payload: dict) -> list[dict]:
    """Extract {from, text} messages from a Meta webhook payload."""
    messages = []
    if not isinstance(payload, dict):
        return messages
    entries = payload.get("entry")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        changes = entry.get("changes")
        for change in changes if isinstance(changes, list) else []:
            if not isinstance(change, dict):
                continue
            value = change.get("value")
            if not isinstance(value, dict):
                continue
            msgs = value.get("messages")
            for msg in msgs if isinstance(msgs, list) else []:
                if not isinstance(msg, dict):
                    continue
                text_obj = msg.get("text")
                text = (text_obj.get("body") or ""
                        if isinstance(text_obj, dict) else "")
                if text:
                    messages.append({
                        "from": str(msg.get("from") or ""),
                        "text": text[:2000],
                        "id": str(msg.get("id") or ""),
                    })
    return messages


# ------------------------------------------------------------------
# 11. Smart follow-up suggestions (v8)
# ------------------------------------------------------------------
_SUGGESTION_STOP = frozenset(
    "what why how when where who which can could should would is are "
    "was were do does did the a an and or of to in for with on at by "
    "me my i you please tell explain write give show list compare "
    "latest current research about into from that this it its "
    "was wie warum wann wo wer kann bitte erkläre erklaere schreib "
    "schreibe zeig zeige der die das und ist ein eine für fuer mit "
    "von zu den im am mir mich".split())


def _suggestion_topic(question: str, answer: str = "") -> str:
    """Short topic phrase from the question (entities first)."""
    raw = re.sub(r"```.*?```", " ", question or "", flags=re.S)
    quoted = re.findall(r"[\"'“]([^\"'”]{3,60})[\"'”]", raw)
    if quoted:
        return quoted[0].strip()
    entities = re.findall(
        r"\b[A-Z][a-zA-Z0-9+#.-]{2,}(?:\s+[A-Z][a-zA-Z0-9+#.-]{2,}){0,2}\b",
        raw)
    entities = [e for e in entities
                if e.lower() not in _SUGGESTION_STOP]
    if entities:
        return entities[0][:60]
    words = [w.strip("?.!,;:()[]") for w in raw.split()]
    kept = [w for w in words
            if w and w.lower() not in _SUGGESTION_STOP and len(w) > 2]
    topic = " ".join(kept[:6]).strip()
    return topic[:60] or "this topic"


def smart_suggestions(question: str, answer: str = "", *,
                      intent: str = "document", language: str = "en",
                      active_agent: str = "",
                      language_script: str | None = None) -> list[str]:
    """3-4 contextual improvised follow-ups for one reply.

    Deterministic templates shaped by intent + topic; the web layer
    may replace these with AI-generated suggestions when a server AI
    provider is configured.  Suggestions are always actionable
    prompts the user can tap, never backend/dataset names.
    """
    topic = _suggestion_topic(question, answer)
    de = language == "de"
    if language not in ("en", "de"):
        # Localised starter follow-ups in the reply language; the
        # web layer may replace these with AI-improvised ones.
        from .languages import suggestions_for
        return suggestions_for(language, language_script)[:4]
    if intent == "coding" or active_agent == "CodeMind-1B":
        out = ([
            "Füge Tests für diesen Code hinzu",
            "Erkläre die Zeit- und Speicherkomplexität",
            "Behandle Randfälle und Fehler sauber",
            "Optimiere den Code und erkläre die Änderung",
        ] if de else [
            "Add tests for this code",
            "Explain the time and space complexity",
            "Handle edge cases and errors cleanly",
            "Optimise this code and explain the change",
        ])
    elif intent == "research" or active_agent == "ResearchMind-1B":
        out = ([
            f"Vergleiche die wichtigsten Alternativen zu {topic}",
            "Welche Belege widersprechen dieser Einschätzung?",
            "Fasse die Ergebnisse als Tabelle zusammen",
            "Was sollte ich als Nächstes prüfen?",
        ] if de else [
            f"Compare the main alternatives for {topic}",
            "What evidence contradicts this view?",
            "Summarise the findings as a table",
            "What should I verify next?",
        ])
    elif intent == "image_generate" or active_agent == "VisionMind-1B":
        out = ([
            "Erstelle eine Variante in einem anderen Stil",
            "Mache es realistischer und detailreicher",
            "Schreibe eine passende Bildunterschrift dazu",
            "Erstelle ein passendes Poster daraus",
        ] if de else [
            "Create a variation in a different style",
            "Make it more realistic and detailed",
            "Write a caption for this image",
            "Turn this into a poster",
        ])
    elif intent in ("cv", "document") and any(
            w in (question or "").lower()
            for w in ("cv", "resume", "lebenslauf", "document",
                      "dokument", "upload")):
        out = ([
            "Fasse die wichtigsten Punkte zusammen",
            "Was fehlt oder ist schwach?",
            "Erstelle eine konkrete Checkliste für mich",
            "Welche Fragen kann ich dazu noch stellen?",
        ] if de else [
            "Summarise the key points",
            "What is missing or weak?",
            "Make me a concrete action checklist",
            "What else can I ask about this?",
        ])
    elif intent == "creative":
        out = ([
            "Schreibe die Fortsetzung",
            "Mache es kürzer und pointierter",
            "Ändere den Ton: witziger",
            "Übersetze es ins Englische",
        ] if de else [
            "Write the continuation",
            "Make it shorter and punchier",
            "Change the tone: funnier",
            "Translate it into Hindi",
        ])
    elif intent in ("greeting", "thanks", "help"):
        out = ([
            "Wie funktioniert UPI in Indien?",
            "Warum ist der Monsun für Indien wichtig?",
            "Schreibe eine Python-Funktion für Primzahlen",
            "Generiere ein Bild vom Taj Mahal bei Sonnenaufgang",
        ] if de else [
            "How does UPI work in India?",
            "Why does the monsoon matter for India?",
            "Write a Python function to check prime numbers",
            "Generate an image of the Taj Mahal at sunrise",
        ])
    elif intent == "conversation":
        out = ([
            "Erzähl mir mehr dazu",
            "Was würdest du an meiner Stelle tun?",
            "Gib mir einen kleinen nächsten Schritt",
            "Erzähl einen Witz dazu",
        ] if de else [
            "Tell me more about that",
            "What would you do in my place?",
            "Give me one small next step",
            "Tell me a joke about it",
        ])
    else:
        out = ([
            f"Erkläre {topic} einfach mit einem Beispiel",
            f"Was sind Vor- und Nachteile von {topic}?",
            f"Recherchiere aktuelle Belege zu {topic}",
            "Was sind die nächsten Schritte für mich?",
        ] if de else [
            f"Explain {topic} simply with an example",
            f"What are the pros and cons of {topic}?",
            f"Research the latest evidence on {topic}",
            "What are the next steps for me?",
        ])
    cleaned: list[str] = []
    seen = {(question or "").strip().lower()}
    for item in out:
        text = re.sub(r"\s+", " ", item).strip()[:120]
        if text and text.lower() not in seen:
            cleaned.append(text)
            seen.add(text.lower())
    return cleaned[:4]


# ------------------------------------------------------------------
# v9: Trust Panel (Truth Score + Decision Confidence combined)
# ------------------------------------------------------------------
def trust_panel(truth: dict, *, decision_confidence=None,
                memory_used: list | None = None,
                abstain_recommended: bool = False,
                active_agent: str = "",
                decision_source: str = "local-router") -> dict:
    """User-facing trust summary (v14): separated honest metrics.

    Summary is words + evidence counts, never a Truth %.  Routing
    confidence is labelled as routing confidence with its source;
    it is not answer correctness.
    """
    truth = truth or {}
    metrics = truth.get("metrics") or {}
    decision_pct = None
    if isinstance(decision_confidence, (int, float)):
        decision_pct = int(round(
            max(0.0, min(1.0, float(decision_confidence))) * 100))
    if truth.get("abstained"):
        level = "honest"
    elif int(truth.get("citation_count") or 0) > 0:
        level = "cited"
    elif (metrics.get("grounding") or {}).get("status") == "fail":
        level = "low"
    else:
        level = "general"
    memory_count = len(memory_used or [])
    bits = []
    citations = int(truth.get("citation_count") or 0)
    if truth.get("abstained"):
        bits.append("Honest abstention")
    elif citations:
        bits.append(f"{citations} citation(s)")
    else:
        bits.append("No documents used")
    script = (metrics.get("script") or {}).get("status")
    if script == "pass":
        bits.append("Script ✓")
    elif script == "fail":
        bits.append("Script ✗")
    if decision_pct is not None:
        bits.append(f"Routing confidence {decision_pct}%")
    if memory_count:
        bits.append(f"Memory used ({memory_count})")
    return {
        "score": None,
        "grounded_pct": None,
        "metrics": metrics,
        "decision_confidence_pct": decision_pct,
        "decision_source": decision_source,
        "level": level,
        "verdict": truth.get("verdict") or "",
        "sources": list(truth.get("sources") or []),
        "source_count": int(truth.get("source_count") or 0),
        "citation_count": citations,
        "contradictions": list(truth.get("contradictions") or []),
        "abstained": bool(truth.get("abstained")),
        "abstain_recommended": bool(abstain_recommended),
        "memory_count": memory_count,
        "active_agent": active_agent,
        "summary": " · ".join(bits),
        "method": truth.get("method") or "",
        "how_calculated": (
            "Grounding = citations actually retrieved and attached. "
            "Language/script/relevance/instruction = automated "
            "verification checks on this answer. Factual "
            "correctness is not independently verified unless "
            "cited evidence is attached. Routing confidence only "
            "describes agent routing, not answer truth. No "
            "percentage is invented."),
    }



# ------------------------------------------------------------------
# Report text sanitation (garbled extraction / placeholder guard)
# ------------------------------------------------------------------
_PLACEHOLDER_RE = re.compile(
    r"\[(?:observation|impact|todo|tbd|placeholder|lorem[^\]]*)\]",
    re.IGNORECASE)
_TEMPLATE_PHRASES = (
    "summarise the history and context of",
    "start with a small, measurable first step",
    "review progress every month",
    "share results with all stakeholders",
    "offers clear value when the recommendations above",
)

def garbled_ratio(text: str) -> float:
    """Fraction of chars that look like extraction/font garble."""
    t = [c for c in (text or "") if not c.isspace()]
    if not t:
        return 0.0
    bad = sum(1 for c in t if c in "?\ufffd" or ord(c) < 32)
    return bad / len(t)

def is_garbled(text: str, threshold: float = 0.08) -> bool:
    t = (text or "").strip()
    if len(t) < 12:
        return garbled_ratio(t) > 0.34
    return garbled_ratio(t) > threshold or "???" in t

def clean_report_text(text: str) -> str:
    """Drop garbled lines/sentences and template placeholders.

    Extracted document text whose font encoding failed arrives as
    runs of '?' (see creator-aggrement.pdf). Such lines must never
    reach a report; neither may [observation]/[impact] placeholders
    or generic template filler.
    """
    kept = []
    for line in (text or "").splitlines():
        line = _PLACEHOLDER_RE.sub("", line).strip(" \t-|")
        if not line:
            kept.append("")
            continue
        if any(ph in line.lower() for ph in _TEMPLATE_PHRASES):
            continue
        # Sentence-level filter so one garbled sentence cannot
        # poison an otherwise readable paragraph.
        parts = re.split(r"(?<=[.!])\s+", line)
        good = [x for x in parts if x.strip() and not is_garbled(x)]
        if good:
            kept.append(" ".join(good))
    out = "\n".join(kept)
    out = re.sub(r"\?{2,}", "", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()

INSUFFICIENT_CONTENT = (
    "Not enough readable content could be extracted from this "
    "document to write a reliable report. The extracted text "
    "appears garbled (a font/encoding problem in the source "
    "file). Please re-upload a text-based PDF/DOCX or paste the "
    "text, and WiseNtry will generate the full report.")

def build_report_sections(title: str, content: str) -> dict:
    """Real extractive report sections, or honest insufficiency.

    Title spelling is preserved exactly as supplied.
    """
    clean = clean_report_text(content)
    sentences = [x.strip() for x in
                 re.split(r"(?<=[.!])\s+", clean.replace("\n", " "))
                 if len(x.strip()) >= 40]
    if len(clean) < 200 or len(sentences) < 2:
        return {"title": title, "sufficient": False,
                "summary": INSUFFICIENT_CONTENT,
                "key_points": [], "analysis": [],
                "recommendations": []}
    words = Counter(w.lower() for w in re.findall(r"[A-Za-z]{4,}", clean))
    def score(sent):
        return sum(words[w.lower()] for w in
                   re.findall(r"[A-Za-z]{4,}", sent))
    ranked = sorted(sentences, key=score, reverse=True)
    key = []
    for sent in ranked:
        if sent not in key:
            key.append(sent[:320])
        if len(key) >= 6:
            break
    analysis = []
    for aspect, keys in (("Benefits", ("benefit", "advantage", "opportunity", "growth")),
                         ("Challenges", ("challenge", "risk", "problem", "penalty", "terminate")),
                         ("Obligations", ("must", "shall", "required", "payment", "fee"))):
        hit = next((x for x in sentences
                    if any(k in x.lower() for k in keys)), None)
        if hit:
            analysis.append({"aspect": aspect,
                             "observation": hit[:240],
                             "impact": "Taken directly from the document text above."})
    return {"title": title, "sufficient": True,
            "summary": " ".join(key[:2]),
            "key_points": key, "analysis": analysis,
            "recommendations": []}


# ------------------------------------------------------------------
# Creator agreement template (fill-in, not legal advice)
# ------------------------------------------------------------------
def build_creator_agreement(fields: dict | None = None) -> str:
    """Professional creator-agreement template with fill-in fields.

    Clearly a template, not legal advice. Unfilled party/commercial
    fields stay as explicit [Fill in: ...] blanks for the user.
    """
    f = fields or {}
    def v(key, label):
        return str(f.get(key) or f"[Fill in: {label}]")
    creator, brand = v("creator_name","Creator Name"), v("brand_name","Brand / Company Name")
    deliverables = v("deliverables","e.g. 2 videos + 4 stories per month")
    fee = v("fee","Fee and currency")
    term = v("term","Start and end date")
    clauses = [
        ("Parties", f"This Creator Agreement is between {brand} (the Brand) and {creator} (the Creator), together the Parties."),
        ("Scope and deliverables", f"The Creator will create and publish: {deliverables}. Content must follow the Brand brief, brand-safety guidelines and applicable platform policies."),
        ("Term", f"This agreement runs for: {term}, unless terminated earlier under clause 10."),
        ("Payment", f"The Brand will pay {fee} within 15 days of invoice approval, by bank transfer. Taxes/TDS apply as per Indian law. Late payment may pause further deliverables."),
        ("Intellectual property and usage rights", "The Creator retains ownership of original content. The Brand receives a non-exclusive licence to repost and use the content on its own channels for 12 months from publication. Paid advertising/whitelisting use requires separate written agreement and fee."),
        ("Exclusivity", "During the term the Creator will not promote direct competitors named in writing by the Brand, if an exclusivity fee is agreed. Otherwise no exclusivity applies."),
        ("Revisions and approval", "The Brand may request up to two reasonable revision rounds per deliverable before publication. The Creator will not publish sponsored content without Brand approval of the final draft."),
        ("Disclosure and advertising compliance (India)", "Sponsored content must carry clear disclosure such as #ad / Paid partnership, following ASCI influencer guidelines, Consumer Protection Act e-commerce rules and platform branded-content tools. Claims must be truthful and substantiated."),
        ("Confidentiality", "Both Parties will keep non-public commercial information, fees and unreleased campaign details confidential during and for 12 months after the term."),
        ("Termination", "Either Party may terminate with 30 days written notice. The Brand will pay for approved work completed before termination. Immediate termination is allowed for material breach or unlawful content."),
        ("Liability", "Neither Party is liable for indirect or consequential loss. Each Party is responsible for its own acts, content it supplies, and compliance with applicable law."),
        ("Governing law", "This agreement is governed by the laws of India. Courts at [Fill in: City] have jurisdiction."),
    ]
    lines = ["CREATOR AGREEMENT", "",
             "Template only - not legal advice. Have a qualified lawyer review before signing.", ""]
    for i,(title,body) in enumerate(clauses,1):
        lines += [f"{i}. {title}", body, ""]
    lines += ["Signatures", "",
              f"For the Brand: {brand}", "Name: ____________________  Signature: ____________________  Date: ____________", "",
              f"Creator: {creator}", "Name: ____________________  Signature: ____________________  Date: ____________"]
    return "\n".join(lines)

def export_creator_agreement_pdf(fields: dict | None = None) -> bytes:
    return export_pdf("Creator Agreement",
                      build_creator_agreement(fields),
                      agent="WiseNtry-1B")


# ------------------------------------------------------------------
# Professional document templates (all types, no garble/placeholders)
# ------------------------------------------------------------------
_DOC_SECTIONS = {
 "report": ["Executive summary","Background","Key findings","Analysis","Recommendations","Conclusion"],
 "proposal": ["Objective","Scope of work","Deliverables","Timeline","Pricing","Terms and next steps"],
 "invoice": ["Seller","Buyer","Items and amounts","Taxes","Total due","Payment details and due date"],
 "letter": ["Sender","Recipient","Subject","Body","Closing","Signature"],
 "resume": ["Name and contact","Professional summary","Skills","Experience","Projects","Education"],
 "business_plan": ["Executive summary","Problem and solution","Market","Business model","Marketing","Financials and milestones"],
 "meeting_notes": ["Meeting details","Attendees","Agenda","Decisions","Action items with owners","Next meeting"],
 "agreement": ["Parties","Scope","Payment","Rights","Confidentiality","Termination","Governing law","Signatures"],
}
def build_document(doc_type: str, title: str, content: str = "",
                   fields: dict | None = None) -> str:
    """Structured professional document; title spelling preserved.

    Real supplied content is cleaned and placed under sections.
    Missing specifics become explicit [Fill in: ...] blanks only.
    Garbled content yields the honest insufficient-content note.
    """
    kind = (doc_type or "report").strip().lower().replace(" ", "_")
    kind = {"cv":"resume","businessplan":"business_plan"}.get(kind, kind)
    if kind == "agreement" and not content:
        return build_creator_agreement(fields)
    sections = _DOC_SECTIONS.get(kind, _DOC_SECTIONS["report"])
    clean = clean_report_text(content)
    f = fields or {}
    lines = [title.strip() or kind.replace("_"," ").title(), "",
             f"Document type: {kind.replace('_',' ').title()}",
             "Prepared with WiseNtry AI", ""]
    if content and not clean:
        lines += [INSUFFICIENT_CONTENT, ""]
    paras = [x.strip() for x in clean.split("\n") if x.strip()]
    for i, section in enumerate(sections, 1):
        lines.append(f"{i}. {section}")
        value = f.get(section.lower().replace(" ","_"))
        if value:
            lines.append(clean_report_text(str(value)))
        elif paras:
            lines.append(paras.pop(0))
        else:
            lines.append(f"[Fill in: {section}]")
        lines.append("")
    if paras:
        lines += ["Additional details", "\n".join(paras), ""]
    return "\n".join(lines).strip()

def export_document_pdf(doc_type: str, title: str, content: str = "",
                        fields: dict | None = None) -> bytes:
    return export_pdf(title, build_document(doc_type, title, content, fields))

# ------------------------------------------------------------------
# v9: Export answer as Markdown / PDF / share card
# ------------------------------------------------------------------
def export_markdown(question: str, answer: str, *,
                    agent: str = "WiseNtry-1B",
                    trust: dict | None = None,
                    citations: list | None = None) -> str:
    answer = clean_report_text(answer) or INSUFFICIENT_CONTENT
    lines = [f"# {question.strip()[:200]}", "",
             f"*Answered by {agent} · WiseNtry AI*", "",
             (answer or "").strip(), ""]
    if trust:
        lines += ["---", f"**Trust:** {trust.get('summary', '')}",
                  f"**Verdict:** {trust.get('verdict', '')}", ""]
    if citations:
        lines.append("## Sources")
        for c in citations:
            if isinstance(c, dict):
                title = c.get("title") or c.get("source") or "Source"
                url = c.get("url") or ""
                lines.append(f"- {title}" + (f" — {url}" if url else ""))
        lines.append("")
    lines.append("*WiseNtry AI — answers with citations, honest "
                 "abstention, Truth Score.*")
    return "\n".join(lines)


def _pdf_escape(text: str) -> str:
    return (text.replace("\\", "\\\\").replace("(", "\\(")
            .replace(")", "\\)"))


def export_pdf(question: str, answer: str, *,
               agent: str = "WiseNtry-1B",
               trust: dict | None = None) -> bytes:
    """PDF export with real Unicode (embedded Noto + HarfBuzz).

    Telugu/Hindi/Tamil/Kannada/Malayalam/Bengali/Gujarati/
    Gurmukhi/Oriya/Urdu/German/English render shaped and extract
    as real text (rag/unicode_pdf.py).  If uharfbuzz or the
    bundled fonts are unavailable, falls back to the Latin-1
    Helvetica writer below and says so in the footer.
    """
    import textwrap
    answer = clean_report_text(answer) or INSUFFICIENT_CONTENT
    try:
        from .unicode_pdf import make_unicode_pdf
        body_lines = [f"Answered by {agent} - WiseNtry AI", "", answer]
        if trust:
            body_lines += ["", f"Trust: {trust.get('summary', '')}",
                           f"Verdict: {trust.get('verdict', '')}"]
        return make_unicode_pdf(
            question.strip()[:200] or "WiseNtry document",
            "\n".join(body_lines),
            footer="WiseNtry AI - citations, honest abstention, "
                   "Truth Score.")
    except Exception:
        pass  # Latin-1 fallback below (honest footer note)
    raw_lines = [question.strip()[:200], "",
                 f"Answered by {agent} - WiseNtry AI", ""]
    for para in (answer or "").splitlines():
        raw_lines += textwrap.wrap(para, 92) or [""]
    if trust:
        raw_lines += ["", f"Trust: {trust.get('summary', '')}",
                      f"Verdict: {trust.get('verdict', '')}"]
    raw_lines += ["", "WiseNtry AI - citations, honest abstention, "
                      "Truth Score. (Markdown export keeps full "
                      "Unicode scripts.)"]
    pages = [raw_lines[i:i + 46]
             for i in range(0, len(raw_lines), 46)] or [[""]]
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add(b"<< /Type /Font /Subtype /Type1 "
                  b"/BaseFont /Helvetica >>")
    page_ids = []
    for page in pages:
        stream = ["BT /F1 11 Tf 48 792 Td 14 TL"]
        for line in page:
            safe = _pdf_escape(
                line.encode("latin-1", "replace").decode("latin-1"))
            stream.append(f"({safe}) Tj T*")
        stream.append("ET")
        data = "\n".join(stream).encode("latin-1", "replace")
        content_id = add(b"<< /Length %d >>\nstream\n%s\nendstream"
                         % (len(data), data))
        page_ids.append((content_id, None))
    pages_id_placeholder = len(objects) + len(page_ids) + 1
    real_page_ids = []
    for content_id, _ in page_ids:
        real_page_ids.append(add(
            b"<< /Type /Page /Parent %d 0 R /MediaBox "
            b"[0 0 612 842] /Contents %d 0 R /Resources "
            b"<< /Font << /F1 %d 0 R >> >> >>"
            % (pages_id_placeholder, content_id, font_id)))
    kids = b" ".join(b"%d 0 R" % i for i in real_page_ids)
    pages_id = add(b"<< /Type /Pages /Kids [%s] /Count %d >>"
                   % (kids, len(real_page_ids)))
    assert pages_id == pages_id_placeholder
    catalog_id = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, body)
    xref = len(out)
    out += b"xref\n0 %d\n" % (len(objects) + 1)
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += (b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n"
            b"%d\n%%%%EOF\n" % (len(objects) + 1, catalog_id, xref))
    return bytes(out)


def export_share_card(question: str, answer: str, *,
                      agent: str = "WiseNtry-1B",
                      trust: dict | None = None) -> str:
    """Self-contained HTML share card (inline CSS, escaped text)."""
    import html as _html
    q = _html.escape(str(question or "").strip()[:200])
    body = _html.escape((clean_report_text(str(answer or "")) or INSUFFICIENT_CONTENT)[:1200])
    summary = _html.escape(str((trust or {}).get("summary") or ""))
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,"
        "initial-scale=1'><title>WiseNtry AI answer</title></head>"
        "<body style='margin:0;background:#171717;color:#f5f5f5;"
        "font-family:system-ui,sans-serif'>"
        "<main style='max-width:680px;margin:24px auto;padding:24px;"
        "background:#212121;border:1px solid #333;border-radius:16px'>"
        "<div style='color:#a78bfa;font-weight:800'>WiseNtry AI · "
        f"{_html.escape(agent)}</div>"
        f"<h1 style='font-size:20px'>{q}</h1>"
        f"<p style='white-space:pre-wrap;line-height:1.55'>{body}</p>"
        + (f"<p style='color:#9ca3af;font-size:13px'>Trust: "
           f"{summary}</p>" if summary else "")
        + "<p style='color:#6b7280;font-size:12px'>Answers with "
          "citations · honest abstention · Truth Score</p>"
          "</main></body></html>")
