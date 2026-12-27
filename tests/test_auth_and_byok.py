"""Tests for Authentication, Role-Based Authorization (RBAC), and real BYOK execution."""

from __future__ import annotations

import json
import types

from fastapi.testclient import TestClient

from api_docs import create_rag_api
from auth import AuthManager, reset_auth_manager, verify_gemini_api_key
from config import get_settings
from rag_service import RAGService, reset_rag_service


def _setup_auth_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth_test.db"))
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-hmac-secret-key-for-ci")
    monkeypatch.setenv("AUTH_ADMIN_PASSWORD", "AdminPass123!")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("API_AUTH_TOKEN", raising=False)

    cfg = get_settings()
    auth_mgr = reset_auth_manager(AuthManager(settings=cfg))
    svc = reset_rag_service(RAGService(settings=cfg, auto_bootstrap=True))
    api = create_rag_api("Test Auth+RBAC+BYOK API")
    return TestClient(api), auth_mgr, svc


def _login(client: TestClient, username: str, password: str) -> str:
    resp = client.post("/api/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    return resp.json()["access_token"]


def test_rbac_enforcement_viewer_analyst_admin(monkeypatch, tmp_path):
    client, auth_mgr, _ = _setup_auth_env(monkeypatch, tmp_path)

    # Create viewer and analyst accounts as admin
    admin_tok = _login(client, "admin", "AdminPass123!")
    auth_mgr.create_user("alice", "ViewerPass123!", role="viewer", actor="admin")
    auth_mgr.create_user("bob", "AnalystPass123!", role="analyst", actor="admin")

    viewer_tok = _login(client, "alice", "ViewerPass123!")
    analyst_tok = _login(client, "bob", "AnalystPass123!")

    # Unauthenticated requests are rejected (401), except /api/health
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/chunks").status_code == 401
    assert client.post("/api/rca", json={"question": "Why errors?"}).status_code == 401

    # Viewer can read chunks & search, but gets 403 on RCA, ingest, rebuild, user admin, BYOK
    v_hdr = {"Authorization": f"Bearer {viewer_tok}"}
    assert client.get("/api/chunks", headers=v_hdr).status_code == 200
    assert client.post("/api/retrieve", json={"query": "payment"}, headers=v_hdr).status_code == 200
    assert client.post("/api/rca", json={"question": "Why errors?"}, headers=v_hdr).status_code == 403
    assert client.post("/api/ingest/logs", json={"raw_text": "ERROR api: fail"}, headers=v_hdr).status_code == 403
    assert client.post("/api/ingest/simulate", json={"n_events": 100}, headers=v_hdr).status_code == 403
    assert client.get("/api/auth/users", headers=v_hdr).status_code == 403
    assert client.post("/api/byok/verify", json={"api_key": "k"}, headers=v_hdr).status_code == 403

    # Analyst can run RCA, ingest logs, and verify BYOK, but gets 403 on stream rebuild & user management
    a_hdr = {"Authorization": f"Bearer {analyst_tok}"}
    assert client.post("/api/rca", json={"question": "Why are payment failures up?"}, headers=a_hdr).status_code == 200
    assert client.post("/api/ingest/logs", json={"raw_text": "ERROR billing: timeout"}, headers=a_hdr).status_code == 200
    assert client.post("/api/ingest/simulate", json={"n_events": 100}, headers=a_hdr).status_code == 403
    assert client.get("/api/auth/users", headers=a_hdr).status_code == 403

    # Admin can manage users/roles and rebuild stream
    adm_hdr = {"Authorization": f"Bearer {admin_tok}"}
    assert client.post("/api/ingest/simulate", json={"n_events": 120}, headers=adm_hdr).status_code == 200
    users_resp = client.get("/api/auth/users", headers=adm_hdr)
    assert users_resp.status_code == 200
    assert len(users_resp.json()["users"]) == 3

    # Promote viewer to analyst and verify she can now run RCA
    patch_resp = client.patch("/api/auth/users/alice", json={"role": "analyst"}, headers=adm_hdr)
    assert patch_resp.status_code == 200
    assert client.post("/api/rca", json={"question": "Check errors"}, headers=v_hdr).status_code == 200


def test_real_byok_verification_and_end_to_end_gemini_execution(monkeypatch, tmp_path):
    client, auth_mgr, _ = _setup_auth_env(monkeypatch, tmp_path)
    auth_mgr.create_user("analyst1", "SecretPass123!", role="analyst", actor="admin")
    tok = _login(client, "analyst1", "SecretPass123!")

    seen_api_keys = []

    class _FakeEmb:
        def __init__(self, vals):
            self.values = vals

    class _FakeModels:
        def __init__(self, api_key):
            self._api_key = api_key

        def embed_content(self, model, contents, config):
            if self._api_key == "invalid-key":
                raise RuntimeError("API_KEY_INVALID")
            seen_api_keys.append(("embed", self._api_key, len(contents)))
            vec = [0.5] * 384
            return types.SimpleNamespace(embeddings=[_FakeEmb(vec) for _ in contents])

        def get(self, model):
            if self._api_key == "invalid-key":
                raise RuntimeError("API_KEY_INVALID")
            return types.SimpleNamespace(name=f"models/{model}")

        def generate_content(self, model, contents, config):
            seen_api_keys.append(("generate", self._api_key))
            if "planning a log root-cause" in contents:
                txt = json.dumps(
                    {
                        "service": "payment-service",
                        "symptom": "failures",
                        "search_query": "payment error",
                        "strategy": "comparative_deploy",
                    }
                )
            elif "Evaluate whether retrieved log evidence" in contents:
                txt = json.dumps(
                    {
                        "sufficient": True,
                        "next_action": "synthesize",
                        "refined_query": None,
                        "reason": "Sufficient evidence gathered.",
                    }
                )
            else:
                txt = "BYOK Gemini confirmed payment-service post-deploy failure spike."
            return types.SimpleNamespace(text=txt)

    class _FakeClient:
        def __init__(self, api_key):
            self.models = _FakeModels(api_key)

    from google import genai

    monkeypatch.setattr(genai, "Client", _FakeClient)

    # 1. Invalid BYOK fails live verification with 400
    bad_res = verify_gemini_api_key("invalid-key")
    assert bad_res["valid"] is False
    bad_http = client.post(
        "/api/byok/verify",
        headers={"Authorization": f"Bearer {tok}", "X-Gemini-Api-Key": "invalid-key"},
    )
    assert bad_http.status_code == 400

    # 2. Valid BYOK passes /api/byok/verify and powers both embeddings + LLM on /api/rca
    good_http = client.post(
        "/api/byok/verify",
        headers={"Authorization": f"Bearer {tok}", "X-Gemini-Api-Key": "user-real-byok-key-99"},
    )
    assert good_http.status_code == 200
    assert good_http.json()["valid"] is True

    rca_http = client.post(
        "/api/rca",
        json={"question": "Why are payment failures spiking?"},
        headers={"Authorization": f"Bearer {tok}", "X-Gemini-Api-Key": "user-real-byok-key-99"},
    )
    assert rca_http.status_code == 200
    payload = rca_http.json()
    assert payload["byok_active"] is True
    assert payload["key_source"] == "byok"
    assert payload["llm_provider"] == "gemini"
    assert payload["embedding_provider"] == "gemini"
    assert "BYOK Gemini confirmed" in payload["answer"]
    assert any(call[0] == "embed" and call[1] == "user-real-byok-key-99" for call in seen_api_keys)
    assert any(call[0] == "generate" and call[1] == "user-real-byok-key-99" for call in seen_api_keys)


def test_first_signup_becomes_admin_and_cannot_self_escalate(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "fresh_auth.db"))
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-hmac-secret")
    monkeypatch.delenv("AUTH_ADMIN_PASSWORD", raising=False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")

    cfg = get_settings()
    reset_auth_manager(AuthManager(settings=cfg))
    reset_rag_service(RAGService(settings=cfg, auto_bootstrap=False))
    client = TestClient(create_rag_api("Test Signup API"))

    # First user becomes admin automatically
    r1 = client.post("/api/auth/register", json={"username": "founder", "password": "Password123!"})
    assert r1.status_code == 200
    assert r1.json()["user"]["role"] == "admin"

    # Second self-registered user defaults to analyst (never admin)
    r2 = client.post("/api/auth/register", json={"username": "teammate", "password": "Password123!"})
    assert r2.status_code == 200
    assert r2.json()["user"]["role"] == "analyst"

    # Tampered token rejected
    bad_tok = r2.json()["access_token"] + "tamper"
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {bad_tok}"}).status_code == 401


def test_groq_and_openrouter_byok_verify_and_live_agent_execution(monkeypatch, tmp_path):
    client, auth_mgr, _ = _setup_auth_env(monkeypatch, tmp_path)
    auth_mgr.create_user("analyst2", "SecretPass123!", role="analyst", actor="admin")
    tok = _login(client, "analyst2", "SecretPass123!")

    seen_http = []

    class _FakeHttpResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    def _fake_get(url, headers=None, timeout=10.0):
        seen_http.append(("GET", url, headers.get("Authorization")))
        if "groq.com" in url:
            return _FakeHttpResp(200, {"data": [{"id": "llama-3.1-8b-instant"}]})
        if "openrouter.ai" in url:
            return _FakeHttpResp(200, {"data": {"label": "free-key"}})
        return _FakeHttpResp(401, {"error": "unauthorized"})

    def _fake_post(url, headers=None, json=None, timeout=30.0):
        seen_http.append(("POST", url, headers.get("Authorization"), json.get("model")))
        user_msg = json["messages"][-1]["content"]
        if "planning a log root-cause" in user_msg:
            content = '{"service": "payment-service", "symptom": "failures", "search_query": "payment error", "strategy": "comparative_deploy"}'
        elif "Evaluate whether retrieved log evidence" in user_msg:
            content = '{"sufficient": true, "next_action": "synthesize", "refined_query": null, "reason": "Confirmed"}'
        else:
            content = f"Confirmed RCA via {json['model']}."
        return _FakeHttpResp(200, {"choices": [{"message": {"content": content}}]})

    import httpx

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(httpx, "post", _fake_post)

    # Test Groq verify + RCA
    g_verify = client.post(
        "/api/byok/verify",
        json={"provider": "groq", "api_key": "gsk_test_123", "model": "llama-3.1-8b-instant"},
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert g_verify.status_code == 200
    assert g_verify.json()["provider"] == "groq"

    g_rca = client.post(
        "/api/rca",
        json={"question": "Why are payment failures spiking?"},
        headers={
            "Authorization": f"Bearer {tok}",
            "X-LLM-Provider": "groq",
            "X-LLM-Api-Key": "gsk_test_123",
        },
    )
    assert g_rca.status_code == 200
    assert g_rca.json()["llm_provider"] == "groq"
    assert g_rca.json()["byok_active"] is True
    assert "Confirmed RCA via llama-3.1-8b-instant" in g_rca.json()["answer"]

    # Test OpenRouter verify + RCA
    o_verify = client.post(
        "/api/byok/verify",
        json={"provider": "openrouter", "api_key": "sk-or-test-456", "model": "openrouter/free"},
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert o_verify.status_code == 200
    assert o_verify.json()["provider"] == "openrouter"

    o_rca = client.post(
        "/api/rca",
        json={"question": "Why are payment failures spiking?"},
        headers={
            "Authorization": f"Bearer {tok}",
            "X-LLM-Provider": "openrouter",
            "X-LLM-Api-Key": "sk-or-test-456",
            "X-LLM-Model": "openrouter/free",
        },
    )
    assert o_rca.status_code == 200
    assert o_rca.json()["llm_provider"] == "openrouter"
    assert "Confirmed RCA via openrouter/free" in o_rca.json()["answer"]
    assert any(item[1].startswith("https://api.groq.com") for item in seen_http)
    assert any(item[1].startswith("https://openrouter.ai") for item in seen_http)


def test_swagger_oauth2_token_and_double_bearer_prefix(monkeypatch, tmp_path):
    client, auth_mgr, _ = _setup_auth_env(monkeypatch, tmp_path)
    auth_mgr.create_user("swagger_user", "SwaggerPass123!", role="analyst", actor="admin")

    # 1. OAuth2 form-urlencoded endpoint backing Swagger Authorize button
    bad_tok = client.post(
        "/api/auth/token",
        data={"grant_type": "password", "username": "swagger_user", "password": "wrong"},
    )
    assert bad_tok.status_code == 401

    tok_resp = client.post(
        "/api/auth/token",
        data={"grant_type": "password", "username": "swagger_user", "password": "SwaggerPass123!"},
    )
    assert tok_resp.status_code == 200
    token = tok_resp.json()["access_token"]
    assert tok_resp.json()["token_type"] == "bearer"

    # 2. Normal Bearer works
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 200

    # 3. Accidental "Bearer Bearer <token>" pasted into Swagger HTTPBearer also works
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer Bearer {token}"}).status_code == 200

    # 4. X-Auth-Token works on direct / self-hosted deployments
    me_resp = client.get("/api/auth/me", headers={"X-Auth-Token": token})
    assert me_resp.status_code == 200
    assert me_resp.json()["user"]["username"] == "swagger_user"


def test_cloud_proxy_query_token_and_status_remap(monkeypatch, tmp_path):
    """Streamlit Community Cloud strips Authorization + custom X-* request headers and rewrites
    401/403/422/429 responses to a generic 500. Auth must still work via ?access_token=<jwt>,
    and those errors must come back as HTTP 400 with the original JSON detail.
    """
    client, auth_mgr, _ = _setup_auth_env(monkeypatch, tmp_path)
    auth_mgr.create_user("cloud_analyst", "CloudPass123!", role="analyst", actor="admin")

    cloud = {"host": "agentic-demo.streamlit.app"}
    local = {"host": "127.0.0.1:8501"}

    # --- Local / self-hosted behaviour is unchanged --------------------------
    local_me = client.get("/api/auth/me", headers=local)
    assert local_me.status_code == 401
    assert local_me.headers["www-authenticate"] == "Bearer"
    assert client.get("/api/auth/me?access_token=bad", headers=local).status_code == 401
    assert client.post(
        "/api/auth/login", headers=local, json={"username": "admin", "password": "wrong"}
    ).status_code == 401
    local_admin_tok = client.post(
        "/api/auth/login", headers=local, json={"username": "admin", "password": "AdminPass123!"}
    ).json()["access_token"]
    assert client.post(
        "/api/retrieve",
        headers={**local, "Authorization": f"Bearer {local_admin_tok}"},
        json={},
    ).status_code == 422
    analyst_local_tok = client.post(
        "/api/auth/token",
        headers=local,
        data={"grant_type": "password", "username": "cloud_analyst", "password": "CloudPass123!"},
    ).json()["access_token"]
    assert client.get(
        "/api/auth/users", headers={**local, "Authorization": f"Bearer {analyst_local_tok}"}
    ).status_code == 403

    # --- Through the Community Cloud host header ------------------------------
    cloud_me = client.get("/api/auth/me", headers=cloud)
    assert cloud_me.status_code == 400  # not 401 -> Cloud would rewrite 401 to 500
    assert "www-authenticate" not in cloud_me.headers
    assert "Authentication required" in cloud_me.json()["detail"]

    bad_tok = client.get("/api/auth/me?access_token=not-a-jwt", headers=cloud)
    assert bad_tok.status_code == 400
    assert "token" in bad_tok.json()["detail"].lower()

    # Query-string token authenticates exactly like Authorization: Bearer
    token = client.post(
        "/api/auth/login",
        headers=cloud,
        json={"username": "admin", "password": "AdminPass123!"},
    ).json()["access_token"]
    ok_me = client.get("/api/auth/me", headers=cloud, params={"access_token": token})
    assert ok_me.status_code == 200
    assert ok_me.json()["user"]["username"] == "admin"
    ok_status = client.get("/api/status", headers=cloud, params={"access_token": token})
    assert ok_status.status_code == 200
    assert ok_status.json()["status"] == "ok"
    ok_items = client.get("/api/items", headers=cloud, params={"access_token": token, "limit": 2})
    assert ok_items.status_code == 200
    assert len(ok_items.json()["items"]) == 2

    # OAuth2 password form + Swagger's empty Basic header (stripped on Cloud in reality)
    tok_resp = client.post(
        "/api/auth/token",
        headers={**cloud, "Authorization": "Basic Og=="},
        data={"grant_type": "password", "username": "cloud_analyst", "password": "CloudPass123!"},
    )
    assert tok_resp.status_code == 200
    analyst_tok = tok_resp.json()["access_token"]

    # Bad credentials become 400 with the JSON detail (instead of Cloud's 500)
    bad_login = client.post(
        "/api/auth/login", headers=cloud, json={"username": "admin", "password": "wrong"}
    )
    assert bad_login.status_code == 400
    assert bad_login.json()["detail"] == "Invalid username or password."
    bad_token_form = client.post(
        "/api/auth/token",
        headers=cloud,
        data={"grant_type": "password", "username": "admin", "password": "wrong"},
    )
    assert bad_token_form.status_code == 400
    assert bad_token_form.json()["detail"] == "Invalid username or password."

    # RBAC 403 -> 400 on Cloud, still with the Forbidden detail
    forbidden = client.get("/api/auth/users", headers=cloud, params={"access_token": analyst_tok})
    assert forbidden.status_code == 400
    assert forbidden.json()["detail"].startswith("Forbidden:")
    assert client.get(
        "/api/status", headers=cloud, params={"access_token": analyst_tok}
    ).status_code == 200

    # Validation errors 422 -> 400 on Cloud
    bad_body = client.post("/api/retrieve", headers=cloud, params={"access_token": token}, json={})
    assert bad_body.status_code == 400
    assert isinstance(bad_body.json()["detail"], list)

    # Non-masked statuses pass through untouched
    assert client.get("/api/does-not-exist", headers=cloud).status_code == 404
    assert client.get("/api/auth/me", headers={**cloud, "X-Forced": "1"}, params={"access_token": token}).status_code == 200
    dup = client.post(
        "/api/auth/register",
        headers=cloud,
        json={"username": "cloud_analyst", "password": "CloudPass123!"},
    )
    assert dup.status_code == 400
    assert "already" in dup.json()["detail"].lower()


def test_signing_secret_persists_across_auth_manager_restarts(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "persist.db"))
    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)

    mgr1 = AuthManager(settings=get_settings())
    user = mgr1.create_user("worker_user", "WorkerPass123!", role="analyst", actor="system")
    tok = mgr1.issue_token(user)

    # Simulate a second worker / container restart reading the same SQLite DB without AUTH_SECRET_KEY env
    mgr2 = AuthManager(settings=get_settings())
    verified = mgr2.verify_token(tok)
    assert verified.username == "worker_user"
