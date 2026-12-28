"""WiseNtry model registry (v12.1): own models first.

Static, honest snapshot loaded from ``training/model_registry.json``
when present (repo checkout / Render deploy includes it), with a
small embedded fallback so health never breaks if the file is
missing. No network, no secrets, instant — safe for /api/health.
Live training telemetry is NOT connected yet; the dashboard labels
this a static snapshot.
"""
from __future__ import annotations

import json
from pathlib import Path

_FALLBACK = {
    "schema_version": 1,
    "updated": "2026-12-15",
    "provider_priority": [
        {"rank": 1, "provider": "wisentry"},
        {"rank": 2, "provider": "llm"},
        {"rank": 3, "provider": "nvidia"},
        {"rank": 4, "provider": "openai"},
    ],
    "models": [
        {"id": "knov-1b", "display_name": "WiseNtry-1B",
         "status": "training",
         "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
         "base_parameters": "1.5B"},
        {"id": "visionmind-1b", "display_name": "VisionMind-1B",
         "status": "trained_adapter_not_hosted",
         "base_model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
         "base_parameters": "~1.07B total"},
    ],
}

_cache: dict | None = None


def load_model_registry() -> dict:
    global _cache
    if _cache is not None:
        return _cache
    path = (Path(__file__).resolve().parent.parent
            / "training" / "model_registry.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data.get("models"):
            raise ValueError("registry shape")
    except Exception:
        data = _FALLBACK
    _cache = data
    return data


def model_registry_summary() -> dict:
    """Health-safe summary: ids/status/base only, no paths/secrets."""
    reg = load_model_registry()
    return {
        "updated": reg.get("updated"),
        "live_telemetry": False,
        "provider_priority": [
            p.get("provider") for p in reg.get("provider_priority", [])
        ],
        "models": [
            {"id": m.get("id"), "status": m.get("status"),
             "base_model": m.get("base_model"),
             "base_parameters": m.get("base_parameters")}
            for m in reg.get("models", [])
        ],
    }
