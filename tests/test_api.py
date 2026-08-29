"""Integration tests for the FastAPI API.

Key acceptance test (PRD Task 4): an exact error-code query like
``ERR_9942_FAIL`` must rank above generic semantic noise.
"""

from __future__ import annotations


SAMPLE_DOCS = [
    # The target document containing the exact error code.
    "System Failure Protocol: ERR_9942_FAIL occurs when DB connections time "
    "out during pool allocation. Recovery: restart the connection pool and "
    "retry the transaction up to 3 times.",
    # Noise documents — semantically related but lacking the exact code.
    "Database connection management best practices recommend using a "
    "connection pool to avoid exhausting resources under heavy load.",
    "Timeout handling in distributed systems often involves exponential "
    "backoff and jitter to prevent thundering-herd retries.",
    "Logging guidelines: every retry attempt should be logged with a "
    "correlation id so that support engineers can trace the failure.",
]


def test_ingest_text_then_query(client):
    # 1. Ingest
    r = client.post(
        "/api/v1/ingest/text",
        json={"texts": SAMPLE_DOCS, "source_label": "manual"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "success"
    assert body["total_chunks"] > 0
    assert body["documents_indexed"] == len(SAMPLE_DOCS)

    # 2. Query for the exact error code.
    q = client.post(
        "/api/v1/query",
        json={
            "query": "What is the error code ERR_9942_FAIL?",
            "use_reranker": False,  # avoid downloading the cross-encoder in CI
            "top_k_retrieval": 10,
            "top_n_final": 3,
        },
    )
    assert q.status_code == 200, q.text
    qbody = q.json()
    assert qbody["query"] == "What is the error code ERR_9942_FAIL?"
    assert isinstance(qbody["answer"], str)
    assert len(qbody["sources"]) > 0

    # The top source MUST contain the exact error code (BM25 precision win).
    top = qbody["sources"][0]
    assert "ERR_9942_FAIL" in top["text"]
    assert top["rrf_score"] > 0


def test_query_before_ingest_returns_404(client):
    r = client.post("/api/v1/query", json={"query": "anything"})
    assert r.status_code == 404


def test_metrics_present(client):
    client.post("/api/v1/ingest/text", json={"texts": SAMPLE_DOCS})
    r = client.post(
        "/api/v1/query",
        json={"query": "ERR_9942_FAIL", "use_reranker": False},
    )
    assert r.status_code == 200
    m = r.json()["metrics"]
    assert "retrieval_latency_ms" in m
    assert "rerank_latency_ms" in m
    assert "generation_latency_ms" in m
    assert m["retrieval_latency_ms"] >= 0


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "bm25_chunks" in body
    assert "ollama_reachable" in body
