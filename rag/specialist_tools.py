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
    # --- model / document-context handled (no specialist claim) ---
    ("doc.qa", "document", "model", None,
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
    ("text.safety", "text", "model", None,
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
