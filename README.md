# Hybrid RAG — Qwen3 + BM25 + ChromaDB + RRF + Cross-Encoder

A local-first, privacy-preserving **Hybrid Retrieval-Augmented Generation** backend that solves the precision/recall trade-off by fusing **BM25 sparse** search with **ChromaDB dense** retrieval via **Reciprocal Rank Fusion (RRF)**, then **Cross-Encoder reranking**, and finally **Qwen3** generation through local **Ollama** — no external API keys, no cloud token costs.

> Implements the PRD in `../hybrid_rag.md` (v1.0 MVP).

---

## Architecture

```
                ┌───────────────────────┐
                │  Document Ingestion   │  (PDF / TXT)
                └───────────┬───────────┘
            ┌───────────────┴───────────────┐
            ▼                               ▼
   [ ChromaDB Vector ]              [ BM25 Keyword ]
   (qwen3-embedding)                (rank_bm25)
            └───────────────┬───────────────┘
                            ▼
                ┌───────────────────────┐
                │  Reciprocal Rank      │  Top 20 candidates
                │  Fusion (RRF, k=60)   │
                └───────────┬───────────┘
                            ▼
                ┌───────────────────────┐
                │ Cross-Encoder         │  Top 5 contexts
                │ (ms-marco-MiniLM-L-6) │
                └───────────┬───────────┘
                            ▼
                ┌───────────────────────┐
                │   Qwen3 LLM (Ollama)  │
                └───────────┬───────────┘
                            ▼
                     [ Structured JSON Response ]
```

### Why hybrid?
- **BM25** excels at exact keyword / identifier matches (e.g. error codes `ERR_9942_FAIL`).
- **Dense** retrieval captures semantic similarity even without lexical overlap.
- **RRF** merges their ranked lists without needing comparable score scales.
- **Cross-Encoder** rescores `(query, doc)` pairs jointly for a final precision boost.

---

## Project structure

```
hybrid-rag-qwen3/
├── app/
│   ├── main.py              # FastAPI entrypoint & global state
│   ├── config.py            # Env-driven settings (pydantic-settings)
│   ├── api/routes.py        # /ingest, /ingest/text, /query, /health
│   ├── core/
│   │   ├── ingestion.py     # PDF/TXT loading + recursive chunking
│   │   ├── retriever.py     # BM25 + ChromaDB + RRF fusion
│   │   ├── reranker.py      # Cross-Encoder reranking
│   │   └── llm.py           # Qwen3 / Ollama client (+ StubLLM)
│   └── models/schemas.py    # Pydantic request/response models
├── tests/
│   ├── test_rrf.py          # RRF math verification
│   ├── test_ingestion.py    # Chunking / tokenization
│   └── test_api.py          # End-to-end API integration
├── data/chroma/             # Persistent vector store
├── sample_data/             # Drop test PDFs/TXTs here
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Prerequisites

1. **Python 3.11**
2. **Ollama** installed and running (https://ollama.com):
   ```bash
   ollama pull qwen3:8b
   ollama pull qwen3-embedding
   ```
   > If Ollama is absent, the API still starts and serves retrieval-only
   > responses via a `StubLLM`; generation returns a placeholder. This makes
   > the test suite runnable without any model downloads.

---

## Setup (local)

```bash
cd hybrid-rag-qwen3
py -3.11 -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
copy .env.example .env            # then edit if needed
uvicorn app.main:app --reload
```

API docs: http://localhost:8000/docs

---

## Setup (Docker)

```bash
docker compose up --build
```

The container reaches a host-installed Ollama via `host.docker.internal:11434`.

---

## API

### `POST /api/v1/ingest`  (multipart upload)
```bash
curl -F "files=@sample_data/manual.pdf" http://localhost:8000/api/v1/ingest
```
```json
{ "status": "success", "documents_indexed": 1, "total_chunks": 42, "execution_time_ms": 320 }
```

### `POST /api/v1/ingest/text`  (raw text)
```bash
curl -X POST http://localhost:8000/api/v1/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"texts": ["..."], "source_label": "manual"}'
```

### `POST /api/v1/query`
```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is ERR_9942_FAIL?","use_reranker":true,"top_k_retrieval":20,"top_n_final":5}'
```
```json
{
  "query": "What is ERR_9942_FAIL?",
  "answer": "Error code ERR_9942_FAIL indicates a database connection timeout...",
  "sources": [
    { "chunk_id": "manual_chunk_0", "text": "...", "rrf_score": 0.0322, "rerank_score": 8.94 }
  ],
  "metrics": { "retrieval_latency_ms": 45, "rerank_latency_ms": 110, "generation_latency_ms": 850 }
}
```

### `GET /api/v1/health`
Reports Chroma readiness, indexed chunk count, and Ollama reachability.

---

## RRF formula

$$
\text{Score}(d) = \sum_{m \in M} \frac{1}{k_{rrf} + r_m(d)}, \quad k_{rrf}=60
$$

where $r_m(d)$ is the 1-based rank of document $d$ in retrieval method $m$.
Implemented as a pure function in `app/core/retriever.py::reciprocal_rank_fusion`
and unit-tested in `tests/test_rrf.py`.

---

## Running tests

```bash
pytest -v
```

The suite uses deterministic fallback embeddings and `StubLLM`, so it runs
**without Ollama or model downloads**. `test_api.py` verifies the PRD's key
acceptance criterion: an exact error-code query (`ERR_9942_FAIL`) ranks above
generic semantic noise.

---

## Configuration

All settings live in `.env` (see `.env.example`). Key knobs:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `LLM_MODEL` | `qwen3:8b` | Generation model |
| `EMBEDDING_MODEL` | `qwen3-embedding` | Embedding model |
| `TOP_K_RETRIEVAL` | `20` | Candidates per retrieval path |
| `RRF_K` | `60` | RRF smoothing constant |
| `TOP_N_FINAL` | `5` | Chunks fed to the LLM |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Chunking params |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | Vector store path |

---

## Definition of Done

- [x] Document ingestion into ChromaDB **and** BM25 index
- [x] RRF correctly merges sparse + dense rankings (unit-tested)
- [x] Cross-Encoder reranker selects top-N contexts
- [x] Qwen3 answers from retrieved context via local Ollama (graceful fallback)
- [x] `pytest` unit + integration tests pass
- [x] README with architecture & setup
