"""Hybrid retrieval engine: BM25 (sparse) + ChromaDB (dense) + RRF fusion.

Design notes
------------
* **Single source of truth for chunks.**  Every indexed chunk lives in an
  in-memory list ``self._chunks``.  Both the BM25 index and ChromaDB reference
  chunks by their position in this list (``chunk_id``).  This guarantees the
  two retrieval paths operate on the *exact same* corpus, as required by the
  PRD.

* **RRF.**  Implemented as a pure function :func:`reciprocal_rank_fusion` so it
  can be unit-tested in isolation (see ``tests/test_rrf.py``).

* **Embeddings.**  Produced by the Ollama ``qwen3-embedding`` model through a
  thin callable.  When Ollama is unreachable, a deterministic hash-based
  fallback embedding is used so the system remains functional for tests / demos
  (clearly logged).
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import settings
from app.core.ingestion import Chunk, _tokenize

logger = logging.getLogger(__name__)


# ── RRF (pure, testable) ──────────────────────────────────────────


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
) -> Dict[str, float]:
    """Reciprocal Rank Fusion.

    Parameters
    ----------
    ranked_lists:
        One sequence of ``chunk_id`` strings per retrieval method, ordered
        best-first.
    k:
        RRF smoothing constant (default 60 per PRD).

    Returns
    -------
    dict mapping ``chunk_id -> rrf_score`` sorted is *not* guaranteed here;
    callers sort as needed.
    """
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


# ── Embedding helpers ─────────────────────────────────────────────


def _ollama_embed(text: str, model: str, base_url: str) -> List[float]:
    """Call Ollama's ``/api/embed`` (or legacy ``/api/embeddings``)."""
    import requests

    for endpoint in ("/api/embed", "/api/embeddings"):
        payload = {"model": model, "input": text} if endpoint.endswith("/embed") else {"model": model, "prompt": text}
        try:
            resp = requests.post(f"{base_url}{endpoint}", json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return data.get("embeddings", [data.get("embedding")])[0] if endpoint.endswith("/embed") else data["embedding"]
        except Exception:
            continue
    raise RuntimeError("Ollama embedding endpoint unreachable")


def _fallback_embed(text: str, dim: int = 4096) -> List[float]:
    """Deterministic hash-based pseudo-embedding (offline / test fallback).

    Not semantically meaningful, but stable & lets ChromaDB work without Ollama.
    """
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    # Expand the 32-byte digest to `dim` floats in [-1, 1].
    vec = np.frombuffer(digest * (dim // 32 + 1), dtype=np.uint8)[:dim].astype(np.float32)
    vec = (vec / 127.5) - 1.0
    norm = np.linalg.norm(vec) or 1.0
    return (vec / norm).tolist()


# ── Retrieval result ──────────────────────────────────────────────


@dataclass
class RetrievalResult:
    chunk: Chunk
    rrf_score: float
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None


# ── Hybrid retriever ──────────────────────────────────────────────


class HybridRetriever:
    """Owns the BM25 index, the ChromaDB collection, and the RRF blend."""

    def __init__(
        self,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        chroma_path: Optional[str] = None,
        collection_name: str = "hybrid_rag",
    ) -> None:
        self._chunks: List[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._collection = None
        self._collection_name = collection_name
        self._chroma_path = chroma_path or str(settings.chroma_path)
        self._embed_fn = embed_fn  # may be None -> resolved lazily
        self._ollama_unreachable = False

    # ── Embedding resolution ──────────────────────────────────────

    def _embed(self, text: str) -> List[float]:
        if self._embed_fn is not None:
            return self._embed_fn(text)
        if not self._ollama_unreachable:
            try:
                return _ollama_embed(text, settings.embedding_model, settings.ollama_base_url)
            except Exception:
                logger.warning(
                    "Ollama embedding unavailable (%s); falling back to hash "
                    "embeddings. Semantic quality will be degraded.",
                    settings.ollama_base_url,
                )
                self._ollama_unreachable = True
        return _fallback_embed(text)

    # ── ChromaDB ──────────────────────────────────────────────────

    def _ensure_collection(self) -> None:
        if self._collection is not None:
            return
        import chromadb

        client = chromadb.PersistentClient(path=self._chroma_path)
        self._collection = client.get_or_create_collection(self._collection_name)

    # ── Indexing ──────────────────────────────────────────────────

    def add_chunks(self, chunks: Sequence[Chunk]) -> int:
        """Add chunks to both indexes. Returns number of chunks added."""
        if not chunks:
            return 0
        start = len(self._chunks)
        self._chunks.extend(chunks)

        # BM25 — rebuilt from full corpus (cheap for MVP-scale corpora).
        self._bm25 = BM25Okapi([c.tokens for c in self._chunks])

        # ChromaDB — upsert new chunks only.
        self._ensure_collection()
        ids = [c.chunk_id for c in chunks]
        embeddings = [self._embed(c.text) for c in chunks]
        metadatas = [{"source": c.source, "index": c.index} for c in chunks]
        documents = [c.text for c in chunks]
        self._collection.upsert(  # type: ignore[union-attr]
            ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents,
        )
        logger.info("Indexed %d chunks (total: %d)", len(chunks), len(self._chunks))
        return len(chunks)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def chroma_ready(self) -> bool:
        return self._collection is not None

    # ── Retrieval ─────────────────────────────────────────────────

    def _bm25_search(self, query: str, k: int) -> List[str]:
        if self._bm25 is None or not self._chunks:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [self._chunks[i].chunk_id for i in order if scores[i] > 0]

    def _dense_search(self, query: str, k: int) -> List[str]:
        if not self._chunks:
            return []
        self._ensure_collection()
        q_emb = self._embed(query)
        res = self._collection.query(  # type: ignore[union-attr]
            query_embeddings=[q_emb], n_results=min(k, len(self._chunks)),
        )
        ids = res.get("ids", [[]])[0]
        return ids

    def retrieve(self, query: str, top_k: int | None = None) -> List[RetrievalResult]:
        """Run dual retrieval + RRF. Returns candidates sorted by RRF score."""
        k = top_k or settings.top_k_retrieval
        t0 = time.perf_counter()

        bm25_ids = self._bm25_search(query, k)
        dense_ids = self._dense_search(query, k)

        scores = reciprocal_rank_fusion([bm25_ids, dense_ids], k=settings.rrf_k)

        # Build rank maps for diagnostics.
        bm25_rank = {cid: r for r, cid in enumerate(bm25_ids, start=1)}
        dense_rank = {cid: r for r, cid in enumerate(dense_ids, start=1)}

        by_id = {c.chunk_id: c for c in self._chunks}
        results: List[RetrievalResult] = []
        for cid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            chunk = by_id.get(cid)
            if chunk is None:
                continue
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    rrf_score=score,
                    bm25_rank=bm25_rank.get(cid),
                    dense_rank=dense_rank.get(cid),
                )
            )

        self.last_retrieval_ms = (time.perf_counter() - t0) * 1000.0
        return results
