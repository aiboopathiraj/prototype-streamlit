"""Tests verifying `app.py`, `asgi_app.py`, `api.py`, Auth gate, RBAC pages, and BYOK UI."""

from __future__ import annotations

import importlib
import sys
import types
from contextlib import asynccontextmanager

import streamlit as st
from fastapi.testclient import TestClient

from auth import AuthManager, reset_auth_manager
from config import get_settings
from rag_service import RAGService, reset_rag_service


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _StateProxy(dict):
    def setdefault(self, k, v=None):
        return super().setdefault(k, v)


def _install_fake_stx(monkeypatch):
    fake_stx = types.ModuleType("stx")
    calls = []

    class FakeStxApp:
        def __init__(self, script_path):
            self.script_path = script_path
            self.mounts = []

        def lifespan(self):
            @asynccontextmanager
            async def _lifespan(_app):
                yield

            return _lifespan

        async def __call__(self, scope, receive, send):  # pragma: no cover
            raise NotImplementedError

    def _rec(name):
        def _fn(*args, **kwargs):
            calls.append((name, args, kwargs))
            return None

        return _fn

    for component in (
        "setup",
        "alert",
        "metric_card",
        "bento_grid",
        "bento_card",
        "badge",
        "prompt_chips",
        "input",
        "textarea",
        "select",
        "number_input",
        "slider",
        "toggle_group",
        "button",
        "link_button",
        "tabs",
        "thinking_block",
        "card",
        "data_grid",
        "json_viewer",
        "empty_state",
        "separator",
        "toast",
    ):
        setattr(fake_stx, component, _rec(component))

    fake_stx.THEMES = ["supabase-dark", "nord"]
    fake_stx.App = FakeStxApp
    fake_stx.standard_routes = list
    fake_stx.standard_middleware = list

    if not hasattr(st.App, "mount"):
        monkeypatch.setattr(
            st.App,
            "mount",
            lambda self, path, app_obj: setattr(self, "_mounted_api", app_obj),
            raising=False,
        )

    monkeypatch.setitem(sys.modules, "stx", fake_stx)
    return calls


def _mock_streamlit_ui(monkeypatch):
    fake_state = _StateProxy()
    monkeypatch.setattr(st, "session_state", fake_state, raising=False)
    monkeypatch.setattr(st, "set_page_config", lambda **kwargs: None)
    monkeypatch.setattr(st, "sidebar", _NullCtx(), raising=False)
    monkeypatch.setattr(
        st,
        "columns",
        lambda spec, **kw: [_NullCtx() for _ in (range(spec) if isinstance(spec, int) else spec)],
    )
    monkeypatch.setattr(st, "expander", lambda *a, **kw: _NullCtx())
    monkeypatch.setattr(st, "form", lambda *a, **kw: _NullCtx())
    monkeypatch.setattr(st, "tabs", lambda labels: [_NullCtx() for _ in labels])
    monkeypatch.setattr(st, "title", lambda *a, **kw: None)
    monkeypatch.setattr(st, "subheader", lambda *a, **kw: None)
    monkeypatch.setattr(st, "caption", lambda *a, **kw: None)
    monkeypatch.setattr(st, "write", lambda *a, **kw: None)
    monkeypatch.setattr(st, "divider", lambda *a, **kw: None)
    monkeypatch.setattr(st, "markdown", lambda *a, **kw: None)
    monkeypatch.setattr(st, "code", lambda *a, **kw: None)
    monkeypatch.setattr(st, "error", lambda *a, **kw: None)
    monkeypatch.setattr(st, "warning", lambda *a, **kw: None)
    monkeypatch.setattr(st, "success", lambda *a, **kw: None)
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: None)
    monkeypatch.setattr(st, "text_input", lambda *a, **kw: fake_state.get(kw.get("key", ""), kw.get("value", "")))
    monkeypatch.setattr(st, "checkbox", lambda *a, **kw: kw.get("value", True))
    monkeypatch.setattr(st, "button", lambda *a, **kw: False)
    monkeypatch.setattr(st, "form_submit_button", lambda *a, **kw: False)
    monkeypatch.setattr(
        st,
        "selectbox",
        lambda label, options=(), key=None, index=0, **kw: fake_state.get(
            key, options[index] if options else "all"
        ),
    )
    return fake_state


def test_fastapi_parent_api_entrypoint(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "ep.db"))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _install_fake_stx(monkeypatch)
    reset_auth_manager(AuthManager(settings=get_settings()))

    sys.modules.pop("api", None)
    api_mod = importlib.import_module("api")
    assert api_mod.api is not None

    client = TestClient(api_mod.api)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_auth_gate_and_role_based_multipage_navigation(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "nav.db"))
    monkeypatch.setenv("AUTH_ADMIN_PASSWORD", "AdminPass123!")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    calls = _install_fake_stx(monkeypatch)
    fake_state = _mock_streamlit_ui(monkeypatch)
    cfg = get_settings()
    auth_mgr = reset_auth_manager(AuthManager(settings=cfg))
    reset_rag_service(RAGService(settings=cfg, auto_bootstrap=True))
    auth_mgr.create_user("viewer1", "ViewerPass123!", role="viewer", actor="admin")

    for mod_name in ("ui_shared", "app", "asgi_app"):
        sys.modules.pop(mod_name, None)
        mod = importlib.import_module(mod_name)
        if mod_name == "app":
            # app.py exposes FastAPI directly as `app` mounting `streamlit_app`
            client = TestClient(mod.app)
            assert client.get("/api/health").status_code == 200
            assert client.get("/api/auth/me").status_code == 401
            assert client.post("/api/auth/login", json={}).status_code == 422
        elif mod_name == "asgi_app":
            assert mod.app is mod.streamlit_app
            assert hasattr(mod.streamlit_app, "_mounted_api")

    from pathlib import Path
    from streamlit.web.server.app_discovery import discover_asgi_app

    assert discover_asgi_app(Path("app.py")).import_string == "app:app"
    assert discover_asgi_app(Path("api.py")).import_string == "api:api"

    nav_calls = []
    ran_pages = []

    class _FakePage:
        def __init__(self, path, title=None, icon=None, url_path=None, default=False):
            self.url_path = url_path

    class _FakeNav:
        def __init__(self, pages):
            self.pages = pages

        def run(self):
            ran_pages.extend(p.url_path for p in self.pages)

    monkeypatch.setattr(st, "Page", _FakePage)
    monkeypatch.setattr(
        st,
        "navigation",
        lambda pages, **kw: nav_calls.append((pages, kw)) or _FakeNav(pages),
    )

    app_mod = sys.modules["app"]

    # 1. Unauthenticated user stops at split About + Login screen (navigation not called)
    app_mod.main()
    assert ran_pages == []
    assert any(c[0] == "card" and c[2].get("key") == "auth_about_card" for c in calls)
    assert any(c[0] == "bento_grid" and c[2].get("key") == "auth_hero_bento" for c in calls)

    # 2. Viewer sees 3 pages (no admin page)
    fake_state["auth_username"] = "viewer1"
    app_mod.main()
    assert ran_pages == ["investigate", "logs", "setup"]

    # 3. Admin sees all 4 pages including Access Control
    ran_pages.clear()
    fake_state["auth_username"] = "admin"
    app_mod.main()
    assert ran_pages == ["investigate", "logs", "setup", "admin"]
    setup_calls = [c for c in calls if c[0] == "setup"]
    assert setup_calls[0][2]["theme"] == "supabase-dark"


def test_short_datetime_and_all_multipage_views(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "views.db"))
    monkeypatch.setenv("AUTH_ADMIN_PASSWORD", "AdminPass123!")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    calls = _install_fake_stx(monkeypatch)
    fake_state = _mock_streamlit_ui(monkeypatch)
    cfg = get_settings()
    reset_auth_manager(AuthManager(settings=cfg))
    reset_rag_service(RAGService(settings=cfg, auto_bootstrap=True))
    fake_state["auth_username"] = "admin"

    for mod_name in (
        "ui_shared",
        "app_pages.investigate",
        "app_pages.logs",
        "app_pages.setup",
        "app_pages.admin",
    ):
        sys.modules.pop(mod_name, None)

    ui_shared = importlib.import_module("ui_shared")
    assert ui_shared.format_short_dt("2027-01-28T10:00:00.123456+00:00") == "28/01/2027T10:00:00"

    inv_mod = importlib.import_module("app_pages.investigate")
    assert any(c[0] == "empty_state" for c in calls)

    inv_mod._cb_prompt("Why are payment failures increasing after the latest deployment?")
    assert fake_state["rca_result"] is not None
    calls.clear()
    inv_mod.render_page()
    assert any(c[0] == "thinking_block" for c in calls)
    assert any(c[0] == "card" for c in calls)

    calls.clear()
    logs_mod = importlib.import_module("app_pages.logs")
    fake_state["logs_search_svc_st"] = "payment-service"
    logs_mod._cb_search_service()
    logs_mod._cb_run_search()
    assert fake_state["rca_search_service"] == "payment-service"
    assert all(hit["service"] == "payment-service" for hit in fake_state["rca_search_results"])

    logs_mod._cb_logs_tab("ingest")
    logs_mod._cb_sample_select("jsonl")
    logs_mod._cb_ingest_logs()
    assert fake_state["rca_ingest_report"]["ingested_events"] == 2
    logs_mod.render_page()
    assert any(c[0] == "prompt_chips" for c in calls)

    calls.clear()
    importlib.import_module("app_pages.setup")
    assert any(c[0] == "bento_grid" for c in calls)

    calls.clear()
    importlib.import_module("app_pages.admin")
    assert any(c[0] == "data_grid" for c in calls)

    # Verify UI BYOK activation & clearing propagates into session state
    monkeypatch.setattr(
        ui_shared,
        "verify_provider_api_key",
        lambda provider, key, model_name=None: {
            "valid": key == "valid-byok",
            "provider": provider,
            "detail": f"Live verified ({provider})",
            "error": "Bad key",
        },
    )
    bad = ui_shared.activate_byok_key("bad", provider="groq")
    assert bad["valid"] is False
    assert fake_state["byok_error"] == "Bad key"

    good = ui_shared.activate_byok_key("valid-byok", provider="groq", model="llama-3.1-8b-instant")
    assert good["valid"] is True
    assert ui_shared.active_byok_config() == ("valid-byok", "groq", "llama-3.1-8b-instant")
    ui_shared.clear_byok_key()
    assert ui_shared.active_byok_key() is None
