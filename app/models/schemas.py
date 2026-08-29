"""Pydantic request/response schemas for the Hybrid RAG API."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


# ── Ingestion ─────────────────────────────────────────────────────


class IngestTextRequest(BaseModel):
    """Raw text payload for ingestion (alternative to file upload)."""

    texts: List[str] = Field(
        ..., min_length=1, description="List of raw text documents to index."
    )
    source_label: str = Field(
        "raw_text", description="Label used in chunk_id naming for these texts."
    )


class IngestResponse(BaseModel):
    status: str
    documents_indexed: int
    total_chunks: int
    execution_time_ms: int


# ── Query ──────────────────────────────────────────────────────────


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    use_reranker: bool = True
    top_k_retrieval: int = Field(20, ge=1, le=100)
    top_n_final: int = Field(5, ge=1, le=20)


class SourceChunk(BaseModel):
    chunk_id: str
    text: str
    rrf_score: float
    rerank_score: float | None = None


class Metrics(BaseModel):
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[SourceChunk]
    metrics: Metrics


# ── Health ─────────────────────────────────────────────────────────


class HealthResponse(BaseModel):
    status: str
    chroma_ready: bool
    bm25_chunks: int
    ollama_reachable: bool
    llm_model: str
