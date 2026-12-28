"""Hybrid retrieval implemented from scratch: BM25 + TF-IDF + RRF fusion.

No third-party libraries and no embeddings service: both rankers are
classic sparse retrieval over the chunk corpus, fused with Reciprocal
Rank Fusion, with a heading-match boost and bilingual query expansion.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .ingest import Chunk
from .model import ModelArtefact, default_model
from .text import expand_query, fuzzy_corrections, normalize, tokenize


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # fused RRF score (with heading boost)
    bm25_score: float
    tfidf_score: float
    bm25_rank: int | None
    tfidf_rank: int | None
    matched_terms: tuple[str, ...]
    phrase_boost: float = 1.0
    fuzzy_terms: tuple[str, ...] = ()


class BM25:
    """Okapi BM25 over a fixed chunk collection."""

    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / len(self.doc_len) if self.doc_len else 0.0
        self.term_freqs = [Counter(t) for t in self.doc_tokens]
        doc_freq: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        n = len(chunks)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def score(self, query_terms: list[str], doc_index: int) -> float:
        if not self.avg_len:
            return 0.0
        freqs = self.term_freqs[doc_index]
        length = self.doc_len[doc_index]
        total = 0.0
        for term in query_terms:
            tf = freqs.get(term, 0)
            if not tf:
                continue
            idf = self.idf.get(term, 0.0)
            denom = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
            total += idf * (tf * (self.k1 + 1)) / denom
        return total

    def rank(
        self, query_terms: list[str], allowed: set[int] | None = None
    ) -> list[tuple[int, float]]:
        indices = range(len(self.chunks)) if allowed is None else sorted(allowed)
        scored = [(i, self.score(query_terms, i)) for i in indices]
        return sorted((s for s in scored if s[1] > 0), key=lambda s: -s[1])


class Tfidf:
    """TF-IDF cosine similarity over the same chunk collection."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        doc_freq: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        n = len(chunks)
        self.idf = {
            term: math.log((1 + n) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        self.doc_vectors = [self._vector(t) for t in self.doc_tokens]
        self.doc_norms = [
            math.sqrt(sum(v * v for v in vector.values())) or 1.0
            for vector in self.doc_vectors
        ]

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        return {
            term: (1 + math.log(count)) * self.idf.get(term, 0.0)
            for term, count in counts.items()
            if self.idf.get(term, 0.0) > 0
        }

    def rank(
        self, query_terms: list[str], allowed: set[int] | None = None
    ) -> list[tuple[int, float]]:
        query_vector = self._vector(query_terms)
        query_norm = math.sqrt(sum(v * v for v in query_vector.values()))
        if not query_norm:
            return []
        scored: list[tuple[int, float]] = []
        indices = range(len(self.doc_vectors)) if allowed is None else sorted(allowed)
        for i in indices:
            vector = self.doc_vectors[i]
            dot = sum(
                weight * vector.get(term, 0.0)
                for term, weight in query_vector.items()
            )
            if dot > 0:
                scored.append((i, dot / (query_norm * self.doc_norms[i])))
        return sorted(scored, key=lambda s: -s[1])


def reciprocal_rank_fusion(
    rankings: list[list[tuple[int, float]]], *, k: int = 60
) -> dict[int, float]:
    """Fuse ranked lists: score(doc) = sum over lists of 1 / (k + rank)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, (doc_index, _score) in enumerate(ranking, start=1):
            fused[doc_index] = fused.get(doc_index, 0.0) + 1.0 / (k + position)
    return fused


class HybridRetriever:
    """BM25 + TF-IDF fused with RRF, heading boost, EN/DE expansion."""

    HEADING_BOOST = 0.35  # multiplicative boost per matched heading term share
    PHRASE_BOOST = 0.15  # multiplicative boost per exact phrase found
    # Curated corpus documents are the primary sources; dataset rows are
    # supplementary. A small prior keeps a near-duplicate FAQ row from
    # outranking the corpus document it summarises, while dataset-only
    # answers (vocabulary, job skills) still rank first.
    DATASET_PRIOR = 0.65
    # Definition-intent queries ("What does X mean?") should surface
    # glossary/vocabulary rows over FAQ prose that merely contains the
    # same words.
    DEFINITION_BOOST = 1.8
    _DEFINITION_TERMS = frozenset(
        {"mean", "means", "meaning", "bedeutet", "translation", "uebersetzung"}
    )
    # Structured-record queries ("what skills/keywords for role X?")
    # should surface role/keyword dataset rows over prose documents.
    STRUCTURED_BOOST = 1.35
    _STRUCTURED_TERMS = frozenset(
        {"skills", "required", "role", "company", "fintech"}
    )

    # WiseNtry-1B learned weights are a gentle nudge, never a
    # ranking override: at most +4% fused score from term weights,
    # and only strong learned expansions join the query.
    TERM_WEIGHT_BOOST_CAP = 0.04
    EXPANSION_MIN_WEIGHT = 0.34
    EXPANSIONS_PER_TERM = 2

    def __init__(
        self, chunks: list[Chunk],
        model: ModelArtefact | dict | None = None,
    ):
        """``model``: None loads the shipped WiseNtry-1B artefact;
        pass ``{}`` to disable learned weights (plain BM25+TF-IDF,
        used by training itself), or a ModelArtefact/dict to apply
        a specific artefact."""
        if not chunks:
            raise ValueError("Cannot build a retriever over zero chunks")
        if model is None:
            self.model = default_model()
        elif isinstance(model, dict):
            self.model = ModelArtefact.from_dict(model) if model else None
        else:
            self.model = model
        self.chunks = chunks
        self.bm25 = BM25(chunks)
        self.tfidf = Tfidf(chunks)
        self.heading_tokens = [
            set(tokenize(f"{c.title} {c.heading}")) for c in chunks
        ]
        self.normalized_texts = [
            normalize(f"{c.title} {c.heading} {c.text}") for c in chunks
        ]
        self.vocabulary = set(self.bm25.idf)
        self.sources = sorted({c.source for c in chunks})

    def _query_terms(self, query: str) -> tuple[list[str], tuple[str, ...]]:
        """Expanded query terms plus fuzzy typo corrections.

        A token that is not in the vocabulary but is within edit
        distance 1 (or a prefix) of a vocabulary term contributes that
        term and its EN/DE synonyms, so "anmeldng" retrieves exactly
        like "anmeldung". Exact tokens are never rewritten.
        """
        terms = expand_query(query)
        seen = set(terms)
        # WiseNtry-1B learned expansions: terms that co-occurred with
        # this question term in training answers (see rag/train.py).
        if self.model and self.model.expansions:
            for token in tokenize(query):
                added = 0
                for target, weight in self.model.expansions.get(token, []):
                    if added >= self.EXPANSIONS_PER_TERM:
                        break
                    if weight < self.EXPANSION_MIN_WEIGHT:
                        continue
                    if target in seen or target not in self.vocabulary:
                        continue
                    seen.add(target)
                    terms.append(target)
                    added += 1
        corrections: list[str] = []
        for token in tokenize(query):
            for correction in fuzzy_corrections(token, self.vocabulary):
                if correction not in corrections:
                    corrections.append(correction)
                for term in expand_query(correction):
                    if term not in seen:
                        seen.add(term)
                        terms.append(term)
        return terms, tuple(corrections)

    @staticmethod
    def _phrases(query: str) -> list[str]:
        """Contiguous multi-word phrases from the raw query (2-3 words)."""
        words = tokenize(query, remove_stopwords=False)
        phrases: list[str] = []
        for size in (3, 2):
            for i in range(len(words) - size + 1):
                phrase = " ".join(words[i:i + size])
                # Skip phrases made only of very short words.
                if any(len(w) >= 4 for w in words[i:i + size]):
                    phrases.append(phrase)
        return phrases

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        source: str | None = None,
        allowed_sources: set[str] | None = None,
    ) -> list[SearchResult]:
        query_terms, corrections = self._query_terms(query)
        if not query_terms:
            return []
        allowed: set[int] | None = None
        if source or allowed_sources is not None:
            wanted = {source} if source else set(allowed_sources or set())
            allowed = {
                i for i, chunk in enumerate(self.chunks) if chunk.source in wanted
            }
            if not allowed:
                return []
        bm25_ranking = self.bm25.rank(query_terms, allowed)
        tfidf_ranking = self.tfidf.rank(query_terms, allowed)
        bm25_scores = dict(bm25_ranking)
        tfidf_scores = dict(tfidf_ranking)
        bm25_ranks = {doc: i + 1 for i, (doc, _) in enumerate(bm25_ranking)}
        tfidf_ranks = {doc: i + 1 for i, (doc, _) in enumerate(tfidf_ranking)}

        fused = reciprocal_rank_fusion([bm25_ranking, tfidf_ranking])
        query_set = set(query_terms)
        phrases = self._phrases(query)
        results: list[SearchResult] = []
        for doc_index, fused_score in fused.items():
            heading_hits = query_set & self.heading_tokens[doc_index]
            boost = 1.0 + self.HEADING_BOOST * (
                len(heading_hits) / max(len(query_set), 1)
            )
            phrase_hits = sum(
                1 for phrase in phrases
                if phrase in self.normalized_texts[doc_index]
            )
            # Cap the phrase contribution so one repeated phrase in a
            # long query cannot dominate genuine term relevance.
            phrase_boost = 1.0 + self.PHRASE_BOOST * min(phrase_hits, 2)
            matched = tuple(
                sorted(query_set & set(self.bm25.doc_tokens[doc_index]))
            )
            query_tokens = set(tokenize(query))
            chunk_text = self.chunks[doc_index].text.lower()
            definition_boost = (
                self.DEFINITION_BOOST
                if (
                    query_tokens & self._DEFINITION_TERMS
                    and chunk_text.startswith("term:")
                )
                else 1.0
            )
            structured_intent = bool(query_tokens & self._STRUCTURED_TERMS) or (
                "keywords" in query_tokens
                and bool(query_tokens & {"cv", "lebenslauf", "resume"})
            )
            structured_boost = (
                self.STRUCTURED_BOOST
                if structured_intent and chunk_text.startswith("role:")
                else 1.0
            )
            term_weight_boost = 1.0
            if self.model and self.model.term_weights:
                learned = sum(
                    self.model.term_weights.get(term, 0.0)
                    for term in matched
                )
                term_weight_boost = 1.0 + min(
                    self.TERM_WEIGHT_BOOST_CAP, 0.01 * learned
                )
            results.append(
                SearchResult(
                    chunk=self.chunks[doc_index],
                    score=fused_score * boost * phrase_boost * definition_boost * structured_boost * term_weight_boost * (
                        self.DATASET_PRIOR
                        if self.chunks[doc_index].metadata.get("kind") == "dataset"
                        else 1.25  # the user's own uploads (CV etc.) first
                        if self.chunks[doc_index].metadata.get("kind") == "upload"
                        else 1.0
                    ),
                    bm25_score=bm25_scores.get(doc_index, 0.0),
                    tfidf_score=tfidf_scores.get(doc_index, 0.0),
                    bm25_rank=bm25_ranks.get(doc_index),
                    tfidf_rank=tfidf_ranks.get(doc_index),
                    matched_terms=matched,
                    phrase_boost=round(phrase_boost, 4),
                    fuzzy_terms=tuple(
                        c for c in corrections if c in matched
                    ),
                )
            )
        results.sort(key=lambda r: -r.score)
        return results[:top_k]
