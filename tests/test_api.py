"""Integration tests for FastAPI endpoints, prefix-aware Swagger UI, and RAGService."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api_docs import create_rag_api
from config import get_settings
from rag_service import RAGService, reset_rag_service


def _make_test_client(monkeypatch) -> TestClient:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("API_AUTH_TOKEN", raising=False)
    svc = RAGService(settings=get_settings(), auto_bootstrap=True)
    reset_rag_service(svc)
    api = create_rag_api("Test Agentic Log RCA API")
    return TestClient(api)


def test_health_status_items_and_docs_endpoints(monkeypatch):
    client = _make_test_client(monkeypatch)

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0
    assert body["events"] == 1000

    status_resp = client.get("/api/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["compression_ratio"] > 5

    items = client.get("/api/items")
    assert items.status_code == 200
    assert len(items.json()["items"]) == body["chunks"]

    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "SwaggerUIBundle" in docs.text

    spec = client.get("/openapi.json")
    assert spec.status_code == 200
    assert "/api/rca" in spec.json()["paths"]


def test_ingest_retrieve_and_rca_endpoints(monkeypatch):
    client = _make_test_client(monkeypatch)

    ingest_resp = client.post(
        "/api/ingest/logs",
        json={
            "raw_text": (
                '[2026-12-27T12:00:00+00:00] ERROR billing-service: Stripe webhook signature mismatch\n'
                '[2026-12-27T12:00:02+00:00] ERROR billing-service: Retry limit exceeded\n'
            ),
            "default_service": "billing-service",
            "default_version": "v2.5.0",
        },
    )
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["ingested_events"] == 2
    assert ingest_resp.json()["added_chunks"] >= 1

    ret_resp = client.post(
        "/api/retrieve",
        json={"query": "Stripe webhook signature mismatch", "top_k": 3, "service": "billing-service"},
    )
    assert ret_resp.status_code == 200
    assert ret_resp.json()["count"] >= 1
    assert ret_resp.json()["results"][0]["service"] == "billing-service"

    rca_resp = client.post(
        "/api/rca",
        json={"question": "Why are payment failures increasing after the latest deployment?", "max_iterations": 3},
    )
    assert rca_resp.status_code == 200
    rca_data = rca_resp.json()
    assert rca_data["answer"]
    assert len(rca_data["agent_steps"]) >= 4
    assert rca_data["correlation"]["deploy_version_changed"] is True


def test_optional_bearer_auth_guard(monkeypatch):
    client = _make_test_client(monkeypatch)
    monkeypatch.setenv("API_AUTH_TOKEN", "secret-token-123")

    # Health remains public; POST /api/rca requires Bearer token
    assert client.get("/api/health").status_code == 200
    assert client.post("/api/rca", json={"question": "check failures"}).status_code == 401
    assert (
        client.post(
            "/api/rca",
            json={"question": "check failures"},
            headers={"Authorization": "Bearer wrong-token"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/rca",
            json={"question": "check failures"},
            headers={"Authorization": "Bearer secret-token-123"},
        ).status_code
        == 200
    )
