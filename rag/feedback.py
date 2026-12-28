"""User feedback + preference pairs for training (v13).

Thumbs up/down with reason chips and A/B choices are appended as
JSONL (``WISENTRY_FEEDBACK_PATH``, default ``data/feedback.jsonl``).
Export produces DPO preference pairs {prompt, chosen, rejected} and
SFT rows from liked answers. No secrets; prompts/answers capped.
"""
from __future__ import annotations

from .envcompat import env_get
import json, os, threading, time
from pathlib import Path

_LOCK = threading.Lock()
REASONS = {"helpful","accurate","wrong","too_long","too_short",
           "not_helpful","image_irrelevant","unclear","wrong_script","other"}

def _path() -> Path:
    return Path(env_get("WISENTRY_FEEDBACK_PATH",
                               "data/feedback.jsonl"))

def _append(row: dict) -> dict:
    row = {"ts": int(time.time()), **row}
    p = _path()
    with _LOCK:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row

def _clean(v, cap=8000):
    return str(v or "").strip()[:cap]

def record_feedback(payload: dict, user_id=None) -> tuple[int, dict]:
    if not isinstance(payload, dict):
        return 400, {"error": "Request body must be a JSON object."}
    rating = str(payload.get("rating") or "").lower()
    if rating not in ("like", "dislike"):
        return 400, {"error": "Field 'rating' must be like or dislike."}
    reason = str(payload.get("reason") or "").lower()
    if reason and reason not in REASONS:
        return 400, {"error": "Unknown feedback reason."}
    question, answer = _clean(payload.get("question")), _clean(payload.get("answer"))
    if not question or not answer:
        return 400, {"error": "Fields 'question' and 'answer' are required."}
    _append({"kind": "feedback", "rating": rating, "reason": reason,
             "prompt": question, "answer": answer,
             "agent": _clean(payload.get("agent"), 60),
             "user_id": user_id})
    return 200, {"ok": True, "stored": "feedback"}

def record_preference(payload: dict, user_id=None) -> tuple[int, dict]:
    if not isinstance(payload, dict):
        return 400, {"error": "Request body must be a JSON object."}
    prompt = _clean(payload.get("prompt") or payload.get("question"))
    chosen, rejected = _clean(payload.get("chosen")), _clean(payload.get("rejected"))
    if not prompt or not chosen or not rejected:
        return 400, {"error": "Fields 'prompt', 'chosen', 'rejected' are required."}
    if chosen == rejected:
        return 400, {"error": "Chosen and rejected must differ."}
    _append({"kind": "preference", "prompt": prompt, "chosen": chosen,
             "rejected": rejected, "user_id": user_id})
    return 200, {"ok": True, "stored": "preference_pair"}

def read_rows(user_id=None) -> list[dict]:
    p = _path()
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            row = json.loads(line)
        except Exception:
            continue
        if user_id is not None and row.get("user_id") != user_id:
            continue
        rows.append(row)
    return rows

def export_training(user_id=None) -> dict:
    """DPO pairs + SFT rows (liked answers) as JSONL strings."""
    dpo, sft = [], []
    for r in read_rows(user_id):
        if r.get("kind") == "preference":
            dpo.append(json.dumps(
                {"prompt": r["prompt"], "chosen": r["chosen"],
                 "rejected": r["rejected"]}, ensure_ascii=False))
        elif r.get("kind") == "feedback" and r.get("rating") == "like":
            sft.append(json.dumps(
                {"messages": [{"role": "user", "content": r["prompt"]},
                              {"role": "assistant", "content": r["answer"]}]},
                ensure_ascii=False))
    return {"dpo_jsonl": "\n".join(dpo), "sft_jsonl": "\n".join(sft),
            "dpo_pairs": len(dpo), "sft_rows": len(sft)}
