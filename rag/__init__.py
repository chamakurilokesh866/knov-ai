"""WiseNtry AI.

Document & world-knowledge assistant in English, German and
Indian languages (Hindi, Telugu, Tamil, Kannada, Malayalam,
Marathi, Bengali, Gujarati, Punjabi, Odia, Assamese, Urdu,
Sanskrit): hybrid BM25 +
TF-IDF retrieval with Reciprocal Rank Fusion, fuzzy typo matching,
multi-dataset ingestion, CV/PDF upload with browser OCR, cited
extractive or server-configured AI answers, abstention, image
retrieval, and a stdlib streaming web app. Standard library only.
"""

from .envcompat import env_get, sync_env

sync_env()

from .answer import Answer, LLMConfig, ai_status, answer_question, env_llm_config
from .router import Route, classify
from .ingest import Chunk, Document, ingest, ingest_many, load_documents
from .retrieval import HybridRetriever, SearchResult

__all__ = [
    "Answer",
    "Chunk",
    "Document",
    "HybridRetriever",
    "LLMConfig",
    "SearchResult",
    "answer_question",
    "ingest",
    "ingest_many",
    "load_documents",
    "env_llm_config",
    "ai_status",
    "Route",
    "classify",
    "env_get",
    "sync_env",
]

from .version import RELEASE_VERSION as __version__
