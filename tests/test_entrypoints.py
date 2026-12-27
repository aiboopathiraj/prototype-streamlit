"""Tests verifying `app.py`, `asgi_app.py`, `api.py`, multipage navigation, and all `app_pages/`."""

from __future__ import annotations

import importlib
import sys
import types
from contextlib import asynccontextmanager

import streamlit as st
from fastapi.testclient import TestClient


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _StateProxy(dict):
    def setdefault(self, k, v=None):
        return super().setdefault(k, v)


def _install_fake_stx(monkeypatch):
    """Provide a minimal stand-in for `streamlit-stx` when running tests offline."""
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
        lambda spec: [_NullCtx() for _ in (range(spec) if isinstance(spec, int) else spec)],
    )
    monkeypatch.setattr(st, "expander", lambda *a, **kw: _NullCtx())
    monkeypatch.setattr(st, "title", lambda *a, **kw: None)
    monkeypatch.setattr(st, "caption", lambda *a, **kw: None)
    monkeypatch.setattr(st, "write", lambda *a, **kw: None)
    monkeypatch.setattr(st, "divider", lambda *a, **kw: None)
    monkeypatch.setattr(st, "markdown", lambda *a, **kw: None)
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: None)
    monkeypatch.setattr(
        st,
        "selectbox",
        lambda label, options=(), key=None, **kw: fake_state.get(key, options[0] if options else "all"),
    )
    return fake_state


def test_fastapi_parent_api_entrypoint(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _install_fake_stx(monkeypatch)

    sys.modules.pop("api", None)
    api_mod = importlib.import_module("api")
    assert api_mod.api is not None

    client = TestClient(api_mod.api)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_multipage_navigation_supabase_dark_only(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    calls = _install_fake_stx(monkeypatch)
    _mock_streamlit_ui(monkeypatch)

    for mod_name in ("ui_shared", "app", "asgi_app"):
        sys.modules.pop(mod_name, None)
        mod = importlib.import_module(mod_name)
        if mod_name in ("app", "asgi_app"):
            assert mod.app is mod.streamlit_app
            assert hasattr(mod.streamlit_app, "_mounted_api")

    page_configs = []
    nav_calls = []
    ran_pages = []

    class _FakePage:
        def __init__(self, path, title=None, icon=None, url_path=None, default=False):
            self.path = path
            self.title = title
            self.icon = icon
            self.url_path = url_path
            self.default = default

    class _FakeNav:
        def __init__(self, pages):
            self.pages = pages

        def run(self):
            ran_pages.extend(p.url_path for p in self.pages)

    monkeypatch.setattr(st, "set_page_config", lambda **kw: page_configs.append(kw))
    monkeypatch.setattr(st, "Page", _FakePage)
    monkeypatch.setattr(
        st,
        "navigation",
        lambda pages, **kw: nav_calls.append((pages, kw)) or _FakeNav(pages),
    )

    app_mod = sys.modules["app"]
    app_mod.main()

    assert page_configs[0]["initial_sidebar_state"] == "expanded"
    assert nav_calls[0][1]["position"] == "sidebar"
    assert nav_calls[0][1]["expanded"] is True
    assert ran_pages == ["investigate", "logs", "setup"]

    setup_calls = [c for c in calls if c[0] == "setup"]
    assert setup_calls[0][2]["theme"] == "supabase-dark"
    assert not any(c[0] in {"theme_picker", "theme_toggle"} for c in calls)


def test_short_datetime_and_all_multipage_views(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    calls = _install_fake_stx(monkeypatch)
    fake_state = _mock_streamlit_ui(monkeypatch)

    for mod_name in (
        "ui_shared",
        "app_pages.investigate",
        "app_pages.logs",
        "app_pages.setup",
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

    # Page 2: search, custom log presets + ingestion, and stream tuning tabs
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

    corpus_rows = logs_mod._format_corpus_rows(
        [{"chunk_id": "c1", "service": "api", "deploy_version": "v1", "event_count": 3, "error_count": 1, "start_time": "2027-01-28T10:00:00+00:00"}]
    )
    assert corpus_rows[0]["start_time"] == "28/01/2027T10:00:00"

    # Page 3: API & Setup
    calls.clear()
    importlib.import_module("app_pages.setup")
    assert any(c[0] == "bento_grid" for c in calls)
    assert any(c[0] == "link_button" for c in calls)
