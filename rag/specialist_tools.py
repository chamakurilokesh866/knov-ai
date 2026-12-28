"""Backend-only specialist tool router (v15.18).

Principle: specialist capabilities live on the server.  The client
never receives the internal registry -- no training-source names,
ids, licences or source URLs are returned by any public payload
built here.  This module knows *tools* (what the server can do),
never *datasets* (what a future model was trained on); the training
registry stays under ``training/`` and is not imported at runtime.

Routing is a precompiled inverted token index: O(prompt tokens),
no model call, no I/O.  Ordinary chat is never hijacked -- a
specialist route fires only on a domain keyword plus a prediction /
extraction intent (or a matching uploaded file).

Honesty contract:
- ``ready``   -- a real deterministic handler exists today; run it.
- ``model``   -- the general model / document context handles it;
                 fall through, claim no specialist result.
- ``planned`` -- needs a trained specialist model that is not
                 deployed yet; abstain honestly instead of letting
                 the general model guess at an image it cannot see.
"""
from __future__ import annotations

import re
import time

ABSTAIN_THRESHOLD = 0.60

# (tool, modality, readiness, backend_tool_id, keywords, safety)
# backend_tool_id is an existing rag.tools id for "ready" entries.
_TOOLS = (
    # --- vision / agriculture / environment (planned models) ---
    ("vision.leaf_disease", "image", "planned", None,
     ("leaf disease", "plant disease", "crop disease", "leaf spot",
      "rice leaf", "aaku rogamu", "patti bimari"),
     "No chemical dosage advice; expert confirmation."),
    ("agri.crop_recommend", "tabular", "planned", None,
     ("crop recommend", "which crop", "soil npk", "fertilizer crop"),
     "Soil-test disclaimer."),
    ("agri.yield_estimate", "tabular", "planned", None,
     ("crop yield", "yield predict", "yield estimate"), ""),
    ("vision.waste_sort", "image", "planned", None,
     ("waste sort", "garbage classify", "trash type", "recycle bin"), ""),
    ("vision.traffic_sign", "image", "planned", None,
     ("traffic sign", "road sign", "verkehrsschild"), ""),
    ("vision.plate_detect", "image", "planned", None,
     ("number plate", "license plate", "licence plate"),
     "Detect/blur only; never store plate text."),
    ("vision.road_damage", "image", "planned", None,
     ("pothole", "road damage", "road crack"), ""),
    ("vision.food", "image", "planned", None,
     ("food recogn", "identify dish", "which food", "food photo"), ""),
    ("vision.objects", "image", "planned", None,
     ("object detect", "detect objects", "what objects"), ""),
    ("vision.sign_language", "video", "planned", None,
     ("sign language", "isl sign", "hand sign mean"), ""),
    ("vision.currency", "image", "planned", None,
     ("currency note", "banknote", "which denomination", "rupee note"),
     "Denomination only; never a counterfeit verdict."),
    ("vision.flood", "image", "planned", None,
     ("flood detect", "flood area", "flooded region"), ""),
    ("vision.ppe", "image", "planned", None,
     ("ppe detect", "helmet detect", "safety gear check"), ""),
    ("vision.vehicle_damage", "image", "planned", None,
     ("vehicle damage", "car damage", "dent detect"), ""),
    ("vision.fashion", "image", "planned", None,
     ("clothing classify", "garment type", "fashion item"), ""),
    ("vision.fish", "image", "planned", None,
     ("fish recogn", "identify fish", "which fish"), ""),
    ("vision.animal", "image", "planned", None,
     ("identify animal", "which animal", "animal recogn"), ""),
    ("vision.hazards", "image", "planned", None,
     ("hazard detect", "industrial hazard", "unsafe condition"), ""),
    ("vision.fire", "image", "planned", None,
     ("fire detect", "wildfire detect", "smoke detect"), ""),
    ("audio.env_sound", "audio", "planned", None,
     ("sound classify", "identify sound", "environmental sound"), ""),
    ("audio.music", "audio", "planned", None,
     ("music note", "instrument recogn", "pitch detect"), ""),
    ("health.risk_info", "tabular", "planned", None,
     ("heart risk predict", "disease risk predict"),
     "Education only; never a diagnosis."),
    # --- ready today: real deterministic handlers ---
    ("doc.invoice_extract", "document", "ready", "extract_fields",
     ("invoice extract", "extract invoice", "invoice fields"), ""),
    ("doc.receipt_extract", "document", "ready", "extract_fields",
     ("receipt extract", "extract receipt", "receipt fields"), ""),
    ("doc.trade_extract", "document", "ready", "extract_fields",
     ("trade document extract", "bill of lading extract"), ""),
    ("doc.ocr", "document", "ready", None,
     ("ocr this", "extract text from image", "scan text",
      "handwriting ocr", "read this image text"), ""),
    ("doc.layout", "document", "ready", "document_xray",
     ("document layout", "layout analyse", "layout analyze",
      "document structure"), ""),
    ("doc.table_html", "document", "ready", "data_table_markdown",
     ("table to markdown", "table structure", "extract table"), ""),
    ("text.summarize", "text", "ready", "text_summarize",
     ("summarize this", "summarise this", "summary of this"), ""),
    ("data.tabular", "tabular", "ready", "data_csv_analyze",
     ("analyze csv", "analyse csv", "csv statistics",
      "tabular predict"), ""),
    ("data.energy", "tabular", "ready", "data_statistics",
     ("energy usage analyze", "appliance energy"), ""),
    ("doc.invoice_validate", "document", "ready",
     "invoice_validate",
     ("invoice validate", "validate invoice",
      "check invoice total", "invoice arithmetic"), ""),
    ("data.table_stats", "tabular", "ready", "table_stats",
     ("table statistics", "chart statistics",
      "table stats", "column statistics"), ""),
    # --- model / document-context handled (no specialist claim) ---
    ("doc.qa", "document", "ready", "document_qa_extractive",
     ("document question", "answer from document",
      "from this pdf answer"), ""),
    ("doc.finance_qa", "document", "model", None,
     ("financial report question", "annual report question",
      "sec filing question"), ""),
    ("doc.legal", "document", "model", None,
     ("contract clause", "legal contract review",
      "merger agreement question"), ""),
    ("doc.gov", "document", "model", None,
     ("government document question", "eu law question",
      "german statute question"), ""),
    ("doc.science", "document", "model", None,
     ("research paper question", "scientific pdf question"), ""),
    ("doc.resume", "document", "model", None,
     ("resume parse", "cv parse", "resume fields"), ""),
    ("doc.chart_qa", "image", "model", None,
     ("chart question", "graph question", "read this chart"), ""),
    ("text.safety", "text", "ready", "spam_phishing_check",
     ("spam check", "phishing check", "is this spam",
      "is this phishing"),
     "Never fetch live URLs from the message."),
    ("code.assist", "text", "model", None,
     ("code help", "fix this code", "explain this code"), ""),
    ("voice.asr_tts", "audio", "model", None,
     ("transcribe audio", "speech to text", "text to speech"), ""),
    ("geo.maps", "vector", "model", None,
     ("map question", "geography question"), ""),
)

_INTENT = ("predict", "detect", "identify", "classify", "recognise",
           "recognize", "check this", "analyse this", "analyze this",
           "extract", "scan", "read this", "what is this",
           "which", "tell me what", "is this")
_IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")
_AUDIO_EXT = (".mp3", ".wav", ".ogg", ".m4a", ".flac")
_DOC_EXT = (".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx")

# Inverted index: first token of each keyword phrase -> tool rows.
_INDEX: dict[str, list[int]] = {}
for _i, _row in enumerate(_TOOLS):
    for _kw in _row[4]:
        _INDEX.setdefault(_kw.split()[0], []).append(_i)


def _modality_of(filenames) -> str | None:
    for name in filenames or ():
        low = str(name).lower()
        if low.endswith(_IMAGE_EXT):
            return "image"
        if low.endswith(_AUDIO_EXT):
            return "audio"
        if low.endswith(_DOC_EXT):
            return "document"
    return None


def route_specialist(prompt: str, filenames=()) -> dict | None:
    """Fast internal route, or None for ordinary chat.

    The returned dict is server-internal.  Use ``public_view`` for
    anything that reaches the client.
    """
    text = (prompt or "").lower()
    if not text.strip():
        return None
    tokens = set(re.findall(r"[a-z0-9]+", text))
    candidates: set[int] = set()
    for tok in tokens:
        candidates.update(_INDEX.get(tok, ()))
    if not candidates:
        return None
    file_modality = _modality_of(filenames)
    has_intent = any(w in text for w in _INTENT)
    best = None
    for i in candidates:
        tool, modality, readiness, backend, keywords, safety = _TOOLS[i]
        hits = [kw for kw in keywords if kw in text]
        if not hits:
            continue
        score = 0.55 + 0.15 * min(len(hits), 2)
        if has_intent:
            score += 0.15
        if file_modality and (file_modality == modality or
                              modality == "document"):
            score += 0.15
        if best is None or score > best["confidence"]:
            best = {"tool": tool, "modality": modality,
                    "readiness": readiness, "backend_tool": backend,
                    "confidence": round(min(score, 0.99), 2),
                    "safety": safety,
                    "has_file": bool(filenames)}
    if best is None or best["confidence"] < 0.70:
        return None
    if best["readiness"] == "planned":
        # Only intercept an actual prediction request; general
        # questions about the topic fall through to the model.
        if not (has_intent or best["has_file"]):
            return None
        best["action"] = "abstain"
    elif best["readiness"] == "ready":
        best["action"] = "run" if best["backend_tool"] else "taskflow"
    else:
        best["action"] = "model"
    return best


def public_view(route: dict | None) -> dict:
    """Client-safe view: no tool ids, no registry details."""
    if not route:
        return {"specialist": False}
    return {"specialist": True, "action": route["action"]}


def specialist_status() -> dict:
    """Health payload fragment.  Boolean only -- hidden registry."""
    return {"specialist_tools": True}


def abstain_message(route: dict) -> str:
    """Honest user-facing abstention; names no internal source."""
    note = f" {route['safety']}" if route.get("safety") else ""
    return ("I can't run that specialist check reliably yet, so I "
            "won't guess a prediction." + note +
            " I can still explain the topic, what to look for, and "
            "the next steps -- just ask.")


def validate_prediction(result) -> dict:
    """Gate for future specialist model outputs (server-side).

    Requires top-3 style predictions with calibrated confidence;
    below the threshold the system abstains, never guesses.
    """
    preds = []
    if isinstance(result, dict):
        raw = result.get("predictions") or []
        if isinstance(raw, list):
            for item in raw[:3]:
                if isinstance(item, dict) and "label" in item:
                    try:
                        conf = float(item.get("confidence"))
                    except (TypeError, ValueError):
                        continue
                    if 0.0 <= conf <= 1.0:
                        preds.append({"label": str(item["label"])[:120],
                                      "confidence": conf})
    preds.sort(key=lambda p: -p["confidence"])
    if not preds or preds[0]["confidence"] < ABSTAIN_THRESHOLD:
        return {"abstained": True, "predictions": preds,
                "reason": "below_confidence_threshold"}
    return {"abstained": False, "predictions": preds,
            "reason": "ok"}


def registry_summary_internal() -> dict:
    """Server/test-only counts.  Never wire this to an endpoint."""
    from collections import Counter
    return {"tools": len(_TOOLS),
            "by_readiness": dict(Counter(r[2] for r in _TOOLS)),
            "by_modality": dict(Counter(r[1] for r in _TOOLS))}


def route_benchmark_ms(prompts) -> float:
    """Mean routing latency in ms (internal diagnostics)."""
    start = time.perf_counter()
    for p in prompts:
        route_specialist(p)
    return (time.perf_counter() - start) * 1000.0 / max(len(prompts), 1)


# ------------------------------------------------------------------
# Deterministic specialist handlers (v15.19 ready-tool expansion).
#
# Real handlers that need no trained model.  Each returns a dict
# with ``abstained`` and ``confidence``; below ABSTAIN_THRESHOLD
# (0.60) the handler abstains instead of guessing.  Backend-only:
# no source/dataset names in any output.
# ------------------------------------------------------------------

import statistics as _statistics


def _money(token: str) -> float | None:
    try:
        return float(token.replace(",", "").replace("₹", "")
                     .replace("$", "").replace("€", "").strip())
    except (ValueError, AttributeError):
        return None


def invoice_arithmetic(text: str) -> dict:
    """Validate invoice line items, subtotal, tax and total.

    Parses ``qty x unit_price = amount`` lines plus labelled
    subtotal / tax % / total, recomputes each, and reports every
    mismatch with expected vs stated.  Abstains when fewer than
    two checkable figures are present.
    """
    raw = str(text or "")
    lines, checks = [], []
    for m in re.finditer(
            r"(\d+(?:\.\d+)?)\s*[x×]\s*[₹$€]?\s*([\d,]+(?:\.\d+)?)"
            r"\s*=\s*[₹$€]?\s*([\d,]+(?:\.\d+)?)", raw):
        qty, unit, stated = (float(m.group(1)), _money(m.group(2)),
                             _money(m.group(3)))
        expected = round(qty * unit, 2)
        ok = abs(expected - stated) <= 0.01
        lines.append({"qty": qty, "unit_price": unit,
                      "stated": stated, "expected": expected,
                      "ok": ok})
        checks.append(ok)
    labelled = {}
    for label in ("subtotal", "tax", "gst", "vat", "total",
                  "grand total", "amount due"):
        m = re.search(r"\b" + label + r"\s*(?:\((\d+(?:\.\d+)?)%\))?\s*[:=]?"
                      r"\s*[₹$€]?\s*([\d,]+(?:\.\d+)?)",
                      raw, re.IGNORECASE)
        if m:
            labelled[label] = {"amount": _money(m.group(2)),
                               "percent": (float(m.group(1))
                                           if m.group(1) else None)}
    subtotal = labelled.get("subtotal", {}).get("amount")
    if lines and subtotal is not None:
        expected = round(sum(l["expected"] for l in lines), 2)
        ok = abs(expected - subtotal) <= 0.01
        checks.append(ok)
        labelled["subtotal"].update(expected=expected, ok=ok)
    tax_entry = next((labelled[k] for k in ("tax", "gst", "vat")
                      if k in labelled), None)
    total = next((labelled[k]["amount"] for k in
                  ("grand total", "amount due", "total")
                  if k in labelled), None)
    if subtotal is not None and tax_entry and total is not None:
        if tax_entry["percent"] is not None:
            expected_tax = round(
                subtotal * tax_entry["percent"] / 100, 2)
            ok = abs(expected_tax - tax_entry["amount"]) <= 0.01
            checks.append(ok)
            tax_entry.update(expected=expected_tax, ok=ok)
        expected_total = round(subtotal + tax_entry["amount"], 2)
        ok = abs(expected_total - total) <= 0.01
        checks.append(ok)
        labelled["total_check"] = {"stated": total,
                                   "expected": expected_total,
                                   "ok": ok}
    if len(checks) < 2:
        return {"abstained": True, "confidence": 0.0,
                "reason": "not_enough_checkable_figures",
                "lines": lines, "labelled": labelled}
    return {"abstained": False, "confidence": 0.98,
            "valid": all(checks), "checks": len(checks),
            "failed": checks.count(False),
            "lines": lines, "labelled": labelled}


_SPAM_SIGNALS = (
    (r"\burgent\b|\bimmediately\b|\bact now\b|\bexpires? (today|soon)\b",
     0.18, "urgency pressure"),
    (r"\b(password|otp|pin|cvv|card number|bank details)\b",
     0.30, "asks for credentials/secrets"),
    (r"\b(verify|confirm|update) your (account|identity|details)\b",
     0.22, "account-verification lure"),
    (r"\b(won|winner|prize|lottery|free money|claim your)\b",
     0.22, "prize/money lure"),
    (r"\b(account (will be|has been) (blocked|suspended|closed))\b",
     0.20, "account threat"),
    (r"\b(dear customer|dear user|dear sir/madam)\b",
     0.10, "generic greeting"),
    (r"\b(click (here|the link)|tap the link)\b",
     0.12, "link-click pressure"),
    (r"\b(gift cards?|bitcoin|crypto payment|wire transfer)\b",
     0.20, "unusual payment request"),
)


def spam_phishing_check(text: str) -> dict:
    """Heuristic spam/phishing risk; never fetches URLs.

    Confidence is calibrated to abstain in the middle: a verdict
    is only returned when the evidence is clearly risky or
    clearly ordinary.  Signals are listed so the user can judge.
    """
    raw = str(text or "")
    lowered = raw.lower()
    signals, score = [], 0.0
    for pattern, weight, label in _SPAM_SIGNALS:
        if re.search(pattern, lowered):
            score += weight
            signals.append(label)
    urls = re.findall(r"https?://([^\s/]+)", lowered)
    for host in urls:
        if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host):
            score += 0.30
            signals.append("link uses a raw IP address")
        elif "xn--" in host:
            score += 0.25
            signals.append("link uses a punycode host")
        elif host in ("bit.ly", "tinyurl.com", "t.co", "goo.gl",
                      "rb.gy", "cutt.ly"):
            score += 0.15
            signals.append("link uses a URL shortener")
    # Display-text vs href mismatch in pasted HTML/markdown.
    for shown, href in re.findall(
            r"\[([^\]]+)\]\((https?://[^)\s]+)\)", raw):
        shown_host = re.search(r"([a-z0-9.-]+\.[a-z]{2,})",
                               shown.lower())
        href_host = re.search(r"https?://([^/\s]+)", href.lower())
        if shown_host and href_host and \
                shown_host.group(1) not in href_host.group(1):
            score += 0.35
            signals.append("link text and destination differ")
            break
    score = min(score, 1.0)
    if score >= 0.45:
        confidence = min(0.60 + score * 0.4, 0.97)
        return {"abstained": False, "verdict": "likely_spam_or_phishing",
                "risk_score": round(score, 2),
                "confidence": round(confidence, 2),
                "signals": signals,
                "advice": "Do not click links or share codes; "
                          "contact the organisation through its "
                          "official app/website instead."}
    if score <= 0.10 and len(raw.split()) >= 8:
        return {"abstained": False, "verdict": "no_strong_signals",
                "risk_score": round(score, 2), "confidence": 0.70,
                "signals": signals,
                "advice": "No strong spam/phishing signals found; "
                          "still verify unexpected requests "
                          "through official channels."}
    return {"abstained": True, "verdict": "uncertain",
            "risk_score": round(score, 2),
            "confidence": round(0.5 - abs(score - 0.27), 2),
            "signals": signals,
            "reason": "below_confidence_threshold"}


def table_stats(text: str) -> dict:
    """Statistics for numeric columns in CSV/markdown table text."""
    rows = []
    for line in str(text or "").splitlines():
        line = line.strip().strip("|")
        if not line or re.fullmatch(r"[-|:\s]+", line):
            continue
        cells = [c.strip() for c in re.split(r"[|,\t;]", line)]
        if len(cells) >= 2:
            rows.append(cells)
    if len(rows) < 2:
        return {"abstained": True, "confidence": 0.0,
                "reason": "no_table_rows_found"}
    header, body = rows[0], rows[1:]
    columns = {}
    for idx, name in enumerate(header):
        values = []
        for row in body:
            if idx < len(row):
                value = _money(row[idx].rstrip("%"))
                if value is not None:
                    values.append(value)
        if len(values) >= 2 and len(values) >= len(body) / 2:
            columns[name or f"column_{idx + 1}"] = {
                "count": len(values),
                "sum": round(sum(values), 4),
                "mean": round(_statistics.fmean(values), 4),
                "median": round(_statistics.median(values), 4),
                "min": min(values), "max": max(values),
                "stdev": (round(_statistics.pstdev(values), 4)
                          if len(values) > 1 else 0.0),
                "first": values[0], "last": values[-1],
                "change_first_to_last": round(
                    values[-1] - values[0], 4),
            }
    if not columns:
        return {"abstained": True, "confidence": 0.0,
                "reason": "no_numeric_columns"}
    return {"abstained": False, "confidence": 0.95,
            "rows": len(body), "columns": columns}


_DOC_STOP = frozenset(
    "what which when where who whom why how the a an is are was "
    "were do does did can could should of to in on at by for "
    "with and or this that it its from as be been".split())


def document_qa_extractive(question: str, document: str) -> dict:
    """Extractive document QA: best supporting sentence or abstain.

    Confidence is question-term coverage of the best sentence;
    below 0.60 the handler abstains rather than guessing.
    """
    def stem(word):
        for suf in ("ing", "ies", "es", "ed", "s"):
            if len(word) > 4 and word.endswith(suf):
                word = word[:-len(suf)] + ("y" if suf == "ies" else "")
                break
        return word[:-1] if len(word) > 4 and word.endswith("e") else word
    terms = {stem(t) for t in re.findall(r"[a-z0-9]+",
                                   str(question or "").lower())
             if t not in _DOC_STOP and len(t) > 2}
    if not terms or not str(document or "").strip():
        return {"abstained": True, "confidence": 0.0,
                "reason": "missing_question_or_document"}
    sentences = [s.strip() for s in re.split(
        r"(?<=[.!?])\s+|\n+", str(document)) if s.strip()]
    best, best_cov = None, 0.0
    for sent in sentences:
        sent_terms = {stem(t) for t in re.findall(r"[a-z0-9]+", sent.lower())}
        coverage = len(terms & sent_terms) / len(terms)
        if coverage > best_cov:
            best, best_cov = sent, coverage
    if best is None or best_cov < ABSTAIN_THRESHOLD:
        return {"abstained": True,
                "confidence": round(best_cov, 2),
                "reason": "below_confidence_threshold"}
    return {"abstained": False, "answer": best,
            "confidence": round(min(0.60 + best_cov * 0.38, 0.98), 2),
            "coverage": round(best_cov, 2)}
