"""FastAPI entrypoint and global application state.

Run with:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html, get_redoc_html
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.api import routes
from app.config import settings
from app.core.llm import LLMClient, Qwen3Client, StubLLM
from app.core.retriever import HybridRetriever

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Global singletons ─────────────────────────────────────────────
_retriever: HybridRetriever | None = None
_llm: LLMClient | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def get_llm() -> LLMClient:
    """Return the active LLM client.

    Uses the real Qwen3/Ollama client by default.  When Ollama is unreachable
    at startup we fall back to :class:`StubLLM` so the API still serves
    retrieval-only responses (and tests run without Ollama).
    """
    global _llm
    if _llm is None:
        client = Qwen3Client()
        if client.is_reachable():
            _llm = client
            logger.info("Ollama reachable — using Qwen3 (%s).", settings.llm_model)
        else:
            _llm = StubLLM()
            logger.warning(
                "Ollama not reachable at %s — using StubLLM. Generation will "
                "be placeholder; retrieval still works. Start Ollama and "
                "restart the server to enable Qwen3.",
                settings.ollama_base_url,
            )
    return _llm


# ── App ───────────────────────────────────────────────────────────

app = FastAPI(
    title="Hybrid RAG (BM25 + ChromaDB + RRF + Qwen3)",
    version="1.0.0",
    description="Local-first hybrid retrieval-augmented generation backend.",
    docs_url=None,        # we serve a custom offline Swagger UI below
    redoc_url=None,       # and a custom offline ReDoc below
)

# Serve Swagger UI assets locally (no CDN dependency).
app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")


@app.on_event("startup")
async def _startup() -> None:
    routes.set_retriever(get_retriever())
    # Pre-warm LLM selection (does not block on model download).
    get_llm()
    logger.info("Startup complete. %d chunks indexed.", get_retriever().chunk_count)


app.include_router(routes.router)


@app.get("/")
async def root():
    from fastapi.responses import FileResponse

    return FileResponse(str(Path(__file__).parent / "static" / "index.html"))


# ── Offline Swagger UI (local assets, no CDN) ─────────────────────


@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html() -> HTMLResponse:
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} — Docs",
        swagger_js_url="/static/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui.css",
        swagger_favicon_url="/static/favicon-32x32.png",
    )


@app.get("/redoc", include_in_schema=False)
async def custom_redoc_html() -> HTMLResponse:
    return get_redoc_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} — ReDoc",
        redoc_js_url="https://cdn.jsdelivr.net/npm/redoc@next/bundles/redoc.standalone.js",
    )
