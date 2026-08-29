"""FastAPI routes: ``/ingest`` and ``/query``."""

from __future__ import annotations

import logging
import time
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.ingestion import chunk_texts, load_documents
from app.core.reranker import CrossEncoderReranker, NoopReranker
from app.core.retriever import HybridRetriever
from app.models.schemas import (
    HealthResponse,
    IngestResponse,
    IngestTextRequest,
    QueryRequest,
    QueryResponse,
    SourceChunk,
    Metrics,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["hybrid-rag"])

# ── Shared singletons (wired up in app.main) ──────────────────────
retriever: HybridRetriever
reranker = CrossEncoderReranker()
noop_reranker = NoopReranker()


def set_retriever(r: HybridRetriever) -> None:
    """Inject the application-wide retriever (called from main.py)."""
    global retriever
    retriever = r


# ── /ingest ───────────────────────────────────────────────────────


@router.post("/ingest", response_model=IngestResponse)
async def ingest_files(files: List[UploadFile] = File(...)):
    """Ingest one or more PDF/TXT uploads."""
    t0 = time.perf_counter()
    saved_paths = []
    for f in files:
        suffix = "." + f.filename.rsplit(".", 1)[-1].lower() if f.filename and "." in f.filename else ".txt"
        import tempfile, os

        fd, path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(await f.read())
        saved_paths.append(path)

    try:
        texts = load_documents(saved_paths)
        chunks = chunk_texts(texts, source_label="upload")
        added = retriever.add_chunks(chunks)
    finally:
        for p in saved_paths:
            try:
                os.remove(p)
            except OSError:
                pass

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return IngestResponse(
        status="success",
        documents_indexed=len(texts),
        total_chunks=retriever.chunk_count,
        execution_time_ms=elapsed_ms,
    )


@router.post("/ingest/text", response_model=IngestResponse)
async def ingest_text(body: IngestTextRequest):
    """Ingest a list of raw text strings."""
    t0 = time.perf_counter()
    chunks = chunk_texts(body.texts, source_label=body.source_label)
    retriever.add_chunks(chunks)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return IngestResponse(
        status="success",
        documents_indexed=len(body.texts),
        total_chunks=retriever.chunk_count,
        execution_time_ms=elapsed_ms,
    )


# ── /query ────────────────────────────────────────────────────────


@router.post("/query", response_model=QueryResponse)
async def query(body: QueryRequest):
    from app.main import get_llm

    llm = get_llm()

    candidates = retriever.retrieve(body.query, top_k=body.top_k_retrieval)
    if not candidates:
        raise HTTPException(
            status_code=404,
            detail="No documents indexed. Call /api/v1/ingest first.",
        )

    rerank_t0 = time.perf_counter()
    active_reranker = reranker if body.use_reranker else noop_reranker
    ranked = active_reranker.rerank(
        body.query,
        [r.chunk for r in candidates],
        top_n=body.top_n_final,
    )
    rerank_ms = (time.perf_counter() - rerank_t0) * 1000.0

    # Map chunk_id -> rrf_score for the response.
    rrf_by_id = {r.chunk.chunk_id: r.rrf_score for r in candidates}
    sources: List[SourceChunk] = []
    contexts: List[str] = []
    for chunk, rerank_score in ranked:
        sources.append(
            SourceChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                rrf_score=round(rrf_by_id.get(chunk.chunk_id, 0.0), 4),
                rerank_score=round(float(rerank_score), 4) if rerank_score is not None else None,
            )
        )
        contexts.append(chunk.text)

    # Generation
    gen_t0 = time.perf_counter()
    try:
        answer = llm.generate(body.query, contexts)
    except Exception as exc:
        # Degrade gracefully: still return retrieval results + a clear message.
        logger.warning("LLM generation failed: %s", exc)
        answer = "[generation unavailable] Ollama/Qwen3 is not reachable. Retrieved context is shown in `sources`."
    gen_ms = (time.perf_counter() - gen_t0) * 1000.0

    return QueryResponse(
        query=body.query,
        answer=answer,
        sources=sources,
        metrics=Metrics(
            retrieval_latency_ms=round(getattr(retriever, "last_retrieval_ms", 0.0), 2),
            rerank_latency_ms=round(rerank_ms, 2),
            generation_latency_ms=round(gen_ms, 2),
        ),
    )


# ── /health ───────────────────────────────────────────────────────


@router.get("/health", response_model=HealthResponse)
async def health():
    from app.main import get_llm

    llm = get_llm()
    reachable = False
    try:
        reachable = llm.is_reachable()
    except Exception:
        reachable = False
    return HealthResponse(
        status="ok",
        chroma_ready=retriever.chroma_ready,
        bm25_chunks=retriever.chunk_count,
        ollama_reachable=reachable,
        llm_model=getattr(llm, "_model", "stub"),
    )
