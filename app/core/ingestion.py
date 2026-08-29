"""Document ingestion & chunking pipeline.

Responsibilities
----------------
1. Load ``.pdf`` / ``.txt`` documents into raw text.
2. Split text into overlapping chunks via ``RecursiveCharacterTextSplitter``.
3. Assign deterministic, traceable ``chunk_id`` values (``<source>_<i>``).
4. Tokenize each chunk for the BM25 index (light, whitespace/punctuation based).

The module is intentionally free of any vector-store or BM25-index logic — it
only produces ``Chunk`` objects.  The :class:`~app.core.retriever.HybridRetriever`
consumes them and owns both indexes.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Chunk:
    """A single indexed text chunk."""

    chunk_id: str
    text: str
    source: str
    index: int  # position within the source document

    @property
    def tokens(self) -> List[str]:
        """BM25 tokenization (lowercased, alphanumeric tokens)."""
        return _tokenize(self.text)


# ── Tokenization ──────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> List[str]:
    """Simple, deterministic tokenizer used by the BM25 index.

    Keeps underscore-separated identifiers (e.g. ``ERR_9942_FAIL``) intact,
    which is critical for exact error-code lookups described in the PRD.
    """
    return [t.lower() for t in _TOKEN_RE.findall(text)]


# ── Loading ───────────────────────────────────────────────────────


def _load_file(path: Path) -> str:
    """Load a single ``.pdf`` or ``.txt`` file into raw text."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = PyPDFLoader(str(path)).load()
        return "\n".join(p.page_content for p in pages)
    if suffix == ".txt":
        docs = TextLoader(str(path)).load()
        return "\n".join(d.page_content for d in docs)
    raise ValueError(f"Unsupported file type: {suffix}")


def load_documents(paths: Sequence[str | Path]) -> List[str]:
    """Load a list of files into a list of raw text strings (one per file)."""
    texts: List[str] = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            logger.warning("Skipping missing file: %s", path)
            continue
        try:
            texts.append(_load_file(path))
            logger.info("Loaded %s (%d chars)", path.name, len(texts[-1]))
        except Exception:
            logger.exception("Failed to load %s", path)
    return texts


# ── Chunking ──────────────────────────────────────────────────────


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_texts(
    texts: Sequence[str],
    source_label: str = "doc",
) -> List[Chunk]:
    """Split raw text strings into :class:`Chunk` objects.

    Parameters
    ----------
    texts:
        One string per source document.
    source_label:
        Base label used in ``chunk_id``.  When multiple texts are supplied,
        each gets its own numeric suffix (``doc_0``, ``doc_1`` …).
    """
    splitter = _splitter()
    chunks: List[Chunk] = []
    for doc_idx, text in enumerate(texts):
        if not text or not text.strip():
            continue
        pieces = splitter.split_text(text)
        label = f"{source_label}_{doc_idx}" if len(texts) > 1 else source_label
        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{label}_chunk_{i}",
                    text=piece,
                    source=label,
                    index=i,
                )
            )
    logger.info("Produced %d chunks from %d documents", len(chunks), len(texts))
    return chunks
