"""Tests for the ingestion / chunking pipeline."""

from app.core.ingestion import Chunk, _tokenize, chunk_texts


def test_tokenize_keeps_underscore_identifiers():
    """Critical PRD requirement: error codes like ERR_9942_FAIL stay intact."""
    tokens = _tokenize("Error code ERR_9942_FAIL occurred at 12:30.")
    assert "err_9942_fail" in tokens
    assert "12" in tokens


def test_chunk_texts_basic():
    text = "Sentence one. " * 200  # ~1800 chars -> multiple chunks
    chunks = chunk_texts([text], source_label="manual")
    assert len(chunks) > 1
    assert all(isinstance(c, Chunk) for c in chunks)
    # chunk_ids are deterministic and sequential
    assert chunks[0].chunk_id == "manual_chunk_0"
    assert chunks[1].chunk_id == "manual_chunk_1"


def test_chunk_texts_multiple_docs_get_suffixed_labels():
    chunks = chunk_texts(["alpha beta " * 100, "gamma delta " * 100], source_label="doc")
    sources = {c.source for c in chunks}
    assert sources == {"doc_0", "doc_1"}


def test_chunk_texts_skips_empty():
    chunks = chunk_texts(["", "   ", "real content here " * 100], source_label="d")
    assert all(c.text.strip() for c in chunks)
    # Only the third doc produced chunks.
    assert all(c.source == "d_2" for c in chunks)
