"""Application configuration.

All runtime settings are loaded from environment variables (or a local
``.env`` file) via ``pydantic-settings``.  Importing ``settings`` anywhere in
the codebase gives access to a single, validated configuration object.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Resolve paths relative to the project root (the folder containing this file's
# parent).  This keeps Chroma storage predictable regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """System-wide configuration for the Hybrid RAG backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Ollama / LLM ──────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen3:8b"
    embedding_model: str = "qwen3-embedding"

    # ── Retrieval / RRF / Reranking ───────────────────────────────
    top_k_retrieval: int = Field(20, ge=1)
    rrf_k: int = Field(60, ge=1)
    top_n_final: int = Field(5, ge=1)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Chunking ──────────────────────────────────────────────────
    chunk_size: int = Field(500, ge=1)
    chunk_overlap: int = Field(50, ge=0)

    # ── Storage ───────────────────────────────────────────────────
    chroma_persist_dir: str = str(PROJECT_ROOT / "data" / "chroma")

    # ── Server ────────────────────────────────────────────────────
    app_host: str = "0.0.0.0"
    app_port: int = 8000

    @property
    def chroma_path(self) -> Path:
        """Resolved, absolute ChromaDB persistence directory."""
        path = Path(self.chroma_persist_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path


# Single shared instance imported across the codebase.
settings = Settings()
