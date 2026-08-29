"""Shared pytest fixtures.

Isolates tests from the real Ollama server and the on-disk Chroma store by:
* pointing ``CHROMA_PERSIST_DIR`` at a temp directory,
* forcing the retriever to use deterministic fallback embeddings, and
* injecting a :class:`StubLLM` so generation never hits the network.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Must be set BEFORE app.config is imported.
_TMP = tempfile.mkdtemp(prefix="hybridrag_test_")
os.environ["CHROMA_PERSIST_DIR"] = str(Path(_TMP) / "chroma")
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:1"  # guaranteed-unreachable

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.core.llm import StubLLM
from app.core.retriever import HybridRetriever, _fallback_embed
from app.main import app, get_llm


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """A TestClient backed by an isolated retriever + stub LLM."""
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))

    retriever = HybridRetriever(
        embed_fn=_fallback_embed,
        chroma_path=str(tmp_path / "chroma"),
        collection_name="test_collection",
    )

    # Force the app to use the stub LLM and the isolated retriever.
    # The startup event calls `routes.set_retriever(get_retriever())`, so we
    # must make `get_retriever` return our isolated retriever — otherwise the
    # module-level global (which persists across tests) clobbers the fixture.
    import app.main as main_mod

    stub = StubLLM()
    monkeypatch.setattr(main_mod, "_llm", stub)
    monkeypatch.setattr(main_mod, "_retriever", retriever)
    monkeypatch.setattr(main_mod, "get_retriever", lambda: retriever)
    routes.set_retriever(retriever)

    with TestClient(app) as c:
        yield c
