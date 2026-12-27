"""Integration tests for FastAPI endpoints, prefix-aware Swagger UI, and Auth/RBAC headers."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api_docs import create_rag_api
from auth import AuthManager, reset_auth_manager
from config import get_settings
from rag_service import RAGService, reset_rag_service


def _make_test_client(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "api_test.db"))
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-api-hmac-secret")
    monkeypatch.setenv("AUTH_ADMIN_PASSWORD", "AdminPass123!")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("API_AUTH_TOKEN", raising=False)

    cfg = get_settings()
    reset_auth_manager(AuthManager(settings=cfg))
    reset_rag_service(RAGService(settings=cfg, auto_bootstrap=True))
    client = TestClient(create_rag_api("Test Agentic Log RCA API"))
    tok = client.post("/api/auth/login", json={"username": "admin", "password": "AdminPass123!"}).json()["access_token"]
    return client, {"Authorization": f"Bearer {tok}"}


def test_health_status_items_and_docs_endpoints(monkeypatch, tmp_path):
    client, hdr = _make_test_client(monkeypatch, tmp_path)

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["auth_enabled"] is True
    assert body["chunks"] > 0

    status_resp = client.get("/api/status", headers=hdr)
    assert status_resp.status_code == 200
    assert status_resp.json()["compression_ratio"] > 5

    items = client.get("/api/items", headers=hdr)
    assert items.status_code == 200
    assert len(items.json()["items"]) == body["chunks"]

    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "SwaggerUIBundle" in docs.text
    assert "swagger-ui-standalone-preset.js" in docs.text
    assert "persistAuthorization: true" in docs.text
    assert "/api/auth/token" in docs.text
    assert "X-Auth-Token" in docs.text

    spec = client.get("/openapi.json")
    assert spec.status_code == 200
    spec_json = spec.json()
    assert "/api/rca" in spec_json["paths"]
    assert "/api/auth/login" in spec_json["paths"]
    assert "/api/byok/verify" in spec_json["paths"]
    assert "OAuth2PasswordBearer" in spec_json["components"]["securitySchemes"]
    assert "HTTPBearer" in spec_json["components"]["securitySchemes"]
    assert "APIKeyHeader" in spec_json["components"]["securitySchemes"]
    cloud_scheme = spec_json["components"]["securitySchemes"]["CloudAccessToken"]
    assert cloud_scheme["in"] == "query" and cloud_scheme["name"] == "access_token"
    assert {"CloudAccessToken": []} in spec_json["paths"]["/api/auth/me"]["get"]["security"]
    # Cloud requests carry the token in the query string (headers are stripped by the proxy)
    assert "withAccessToken" in docs.text
    assert 'searchParams.set("access_token", token)' in docs.text
    assert "req.url = withAccessToken(req.url, token)" in docs.text


def test_ingest_retrieve_and_rca_endpoints(monkeypatch, tmp_path):
    client, hdr = _make_test_client(monkeypatch, tmp_path)

    ingest_resp = client.post(
        "/api/ingest/logs",
        headers=hdr,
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
        headers=hdr,
        json={"query": "Stripe webhook signature mismatch", "top_k": 3, "service": "billing-service"},
    )
    assert ret_resp.status_code == 200
    assert ret_resp.json()["count"] >= 1
    assert ret_resp.json()["results"][0]["service"] == "billing-service"

    rca_resp = client.post(
        "/api/rca",
        headers=hdr,
        json={"question": "Why are payment failures increasing after the latest deployment?", "max_iterations": 3},
    )
    assert rca_resp.status_code == 200
    rca_data = rca_resp.json()
    assert rca_data["answer"]
    assert len(rca_data["agent_steps"]) >= 4
    assert rca_data["correlation"]["deploy_version_changed"] is True


def test_optional_service_token_guard(monkeypatch, tmp_path):
    client, _hdr = _make_test_client(monkeypatch, tmp_path)
    monkeypatch.setenv("API_AUTH_TOKEN", "secret-token-123")

    assert client.get("/api/health").status_code == 200
    assert client.post("/api/rca", json={"question": "check failures"}).status_code == 401
    assert (
        client.post(
            "/api/rca",
            json={"question": "check failures"},
            headers={"Authorization": "Bearer wrong-token"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/rca",
            json={"question": "check failures"},
            headers={"Authorization": "Bearer secret-token-123"},
        ).status_code
        == 200
    )
