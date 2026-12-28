"""WiseNtry-1B artefact loading.

WiseNtry-1B is *not* a neural language model. It is a small JSON
artefact of statistics learned from QA data by ``rag/train.py``
(term weights, query-expansion weights and a calibrated abstention
threshold) that the BM25 + TF-IDF retriever and the confidence gate
apply at runtime. See ``rag/train.py`` for the honest description of
what is learned and how.

The shipped artefact lives at ``data/model/knov-1b.json`` and can
be regenerated with ``python -m rag train``. Set the environment
variable ``WISENTRY_MODEL_PATH`` to load a different artefact, or to
an empty string to disable the artefact entirely (plain v2 behaviour).
A missing or malformed artefact is never fatal: the system falls
back to the built-in defaults.
"""

from __future__ import annotations

from .envcompat import env_get

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

MODEL_NAME = "WiseNtry-1B"
MODEL_ID = "knov-1b"
CODEMIND_NAME = "CodeMind-1B"  # coding agent (v5)
CODEMIND_ID = "codemind-1b"
VISIONMIND_NAME = "VisionMind-1B"  # image generation agent (v6.1)
VISIONMIND_ID = "visionmind-1b"
RESEARCHMIND_NAME = "ResearchMind-1B"  # research agent (v8)
RESEARCHMIND_ID = "researchmind-1b"
DEEPSEEK_NAME = "DeepSeek (third-party)"  # external provider, v14.2
DEEPSEEK_ID = "deepseek"
GPT_OSS_NAME = "gpt-oss-20b (third-party)"  # OpenAI open-weight, not ChatGPT
GPT_OSS_ID = "gpt-oss"
AGENT_MODES = ("auto", MODEL_ID, CODEMIND_ID, VISIONMIND_ID,
               RESEARCHMIND_ID, DEEPSEEK_ID, GPT_OSS_ID)
COMING_SOON_MODELS = {"knov-2b": "WiseNtry-2B", "knov-3b": "WiseNtry-3B",
                      "wisentry-2b": "WiseNtry-2B",
                      "wisentry-3b": "WiseNtry-3B"}

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "model" / "knov-1b.json"
)

# Built-in abstention threshold, used when no artefact is present.
DEFAULT_ABSTENTION_THRESHOLD = 0.32


@dataclass(frozen=True)
class ModelArtefact:
    """Learned retrieval/calibration statistics (see rag/train.py)."""

    model: str = MODEL_NAME
    version: str = "0"
    abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD
    term_weights: dict = field(default_factory=dict)
    expansions: dict = field(default_factory=dict)
    training_counts: dict = field(default_factory=dict)
    trained_at: str = ""

    @classmethod
    def from_dict(cls, payload: object) -> "ModelArtefact | None":
        if not isinstance(payload, dict):
            return None
        try:
            threshold = float(payload.get("abstention_threshold",
                                          DEFAULT_ABSTENTION_THRESHOLD))
        except (TypeError, ValueError):
            return None
        if not 0.0 < threshold < 1.0:
            return None
        term_weights = payload.get("term_weights") or {}
        expansions = payload.get("expansions") or payload.get("synonym_weights") or {}
        if not isinstance(term_weights, dict) or not isinstance(expansions, dict):
            return None
        clean_weights = {}
        for term, weight in term_weights.items():
            try:
                clean_weights[str(term)] = max(0.0, min(1.0, float(weight)))
            except (TypeError, ValueError):
                continue
        clean_expansions: dict[str, list[tuple[str, float]]] = {}
        for term, targets in expansions.items():
            if not isinstance(targets, list):
                continue
            cleaned = []
            for target in targets:
                # Artefact shape: [term, weight] pairs (or bare terms).
                if isinstance(target, (list, tuple)) and len(target) == 2:
                    name, weight = target
                else:
                    name, weight = target, 0.5
                try:
                    cleaned.append((str(name), max(0.0, min(1.0, float(weight)))))
                except (TypeError, ValueError):
                    continue
            if cleaned:
                clean_expansions[str(term)] = cleaned
        return cls(
            # Shipped artefact still says Knov-1B; display name renamed.
            model=MODEL_NAME if str(payload.get("model") or "") in ("", "Knov-1B", "WiseNtry-1B") else str(payload.get("model")),
            version=str(payload.get("version") or "0"),
            abstention_threshold=threshold,
            term_weights=clean_weights,
            expansions=clean_expansions,
            training_counts=payload.get("training_counts") or {},
            trained_at=str(payload.get("trained_at") or ""),
        )


def load_model(path: str | Path | None = None) -> ModelArtefact | None:
    """Load an artefact from ``path`` (default: env var or shipped file).

    Returns None when disabled, missing or malformed — callers then
    use built-in defaults, so a bad artefact can never break serving.
    """
    if path is None:
        env_path = env_get("WISENTRY_MODEL_PATH")
        if env_path is not None:
            if not env_path.strip():
                return None  # explicitly disabled
            path = env_path
        else:
            path = DEFAULT_MODEL_PATH
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return ModelArtefact.from_dict(payload)


_CACHED: ModelArtefact | None = None
_CACHE_LOADED = False


def default_model() -> ModelArtefact | None:
    """The shipped artefact, loaded once per process."""
    global _CACHED, _CACHE_LOADED
    if not _CACHE_LOADED:
        _CACHED = load_model()
        _CACHE_LOADED = True
    return _CACHED


def calibrated_threshold() -> float:
    model = default_model()
    return model.abstention_threshold if model else DEFAULT_ABSTENTION_THRESHOLD
