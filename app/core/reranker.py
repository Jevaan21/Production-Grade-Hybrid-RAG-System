"""Cross-Encoder reranking.

Wraps ``cross-encoder/ms-marco-MiniLM-L-6-v2`` via ``sentence-transformers``
and rescores ``(query, document)`` pairs produced by the RRF fusion stage.

The model is loaded lazily on first use so that:
* the API can start even when the model is not yet downloaded, and
* unit tests can inject a fake reranker without pulling GBs of weights.
"""

from __future__ import annotations

import logging
from typing import List, Protocol

from app.config import settings
from app.core.ingestion import Chunk

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    """Structural type any reranker must satisfy."""

    def rerank(self, query: str, candidates: List[Chunk], top_n: int) -> List[tuple[Chunk, float]]:
        """Return ``(chunk, rerank_score)`` pairs sorted desc, truncated to ``top_n``."""
        ...


class CrossEncoderReranker:
    """Real reranker backed by ``sentence-transformers`` CrossEncoder."""

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or settings.reranker_model
        self._model = None  # lazy

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder: %s", self._model_name)
            self._model = CrossEncoder(self._model_name)
            logger.info("Cross-encoder ready.")

    def rerank(self, query: str, candidates: List[Chunk], top_n: int) -> List[tuple[Chunk, float]]:
        if not candidates:
            return []
        self._ensure_loaded()
        pairs = [(query, c.text) for c in candidates]
        scores = self._model.predict(pairs)  # type: ignore[union-attr]
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_n]


class NoopReranker:
    """Pass-through reranker used when reranking is disabled.

    Preserves RRF order and assigns a neutral score of 0.0.
    """

    def rerank(self, query: str, candidates: List[Chunk], top_n: int) -> List[tuple[Chunk, float]]:
        return [(c, 0.0) for c in candidates[:top_n]]
