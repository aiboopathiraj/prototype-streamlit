"""Multipage Agentic Log RCA Console (Streamlit + streamlit-stx) + FastAPI root app.

Dual-mode entrypoint compatible with:
    streamlit run app.py        # Community Cloud / local ASGI discovery
    python app.py               # Self-contained uvicorn launcher
    uvicorn app:app --port 8501

Uses FastAPI as the top-level ASGI router (`app = FastAPI(...)` with
`app.mount("/", streamlit_app)`) so FastAPI exception handlers (`401`, `422`),
OAuth2/X-Auth-Token auth, and request bodies execute natively without passing
through `st.App.mount`, while `stx.App` serves all Streamlit UI routes.
"""

from __future__ import annotations

import sys
from pathlib import Path

APP = Path(__file__).resolve()
if str(APP.parent) not in sys.path:
    sys.path.insert(0, str(APP.parent))

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

import stx
from config import get_settings
from ui_shared import apply_supabase_dark_theme, render_auth_gate, render_sidebar

PAGES_DIR = APP.parent / "app_pages"


def main() -> None:
    """Configure Supabase Dark theme, enforce Auth/RBAC gate, and route multipage app."""
    st.set_page_config(
        page_title="Agentic Log RCA — Gemini + LangGraph",
        page_icon=":material/auto_awesome:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_supabase_dark_theme()

    user = render_auth_gate()
    if user is None:
        return

    render_sidebar(user)

    pages = [
        st.Page(
            str(PAGES_DIR / "investigate.py"),
            title="RCA Assistant",
            icon=":material/search:",
            url_path="investigate",
            default=True,
        ),
        st.Page(
            str(PAGES_DIR / "logs.py"),
            title="Log Explorer",
            icon=":material/database:",
            url_path="logs",
        ),
        st.Page(
            str(PAGES_DIR / "setup.py"),
            title="API & BYOK",
            icon=":material/tune:",
            url_path="setup",
        ),
    ]
    if user.can("users:manage"):
        pages.append(
            st.Page(
                str(PAGES_DIR / "admin.py"),
                title="Access Control",
                icon=":material/admin_panel_settings:",
                url_path="admin",
            )
        )

    nav = st.navigation(pages, position="sidebar", expanded=True)
    nav.run()


def _has_script_run_context() -> bool:
    """True while Streamlit executes this file as a page script."""
    try:
        return get_script_run_ctx(suppress_warning=True) is not None
    except TypeError:  # pragma: no cover
        return get_script_run_ctx() is not None


if _has_script_run_context():
    main()
else:
    try:
        from fastapi import FastAPI

        from api_docs import configure_rag_api
    except ImportError:  # pragma: no cover
        app = st.App(
            APP,
            routes=stx.standard_routes(),
            middleware=stx.standard_middleware(),
        )
        streamlit_app = app
    else:
        streamlit_app = stx.App(APP)
        # Keep literal FastAPI(...) assignment so Streamlit's AST ASGI discovery finds app:app
        app = FastAPI(
            title="Agentic Log RCA API",
            docs_url=None,
            redoc_url=None,
            lifespan=streamlit_app.lifespan(),
        )
        configure_rag_api(app)
        app.mount("/", streamlit_app)

    if __name__ == "__main__":
        cfg = get_settings()
        if isinstance(app, st.App):
            app.run(config={"server.port": cfg.port, "server.address": cfg.host})
        else:
            import uvicorn

            uvicorn.run(app, host=cfg.host, port=cfg.port)
