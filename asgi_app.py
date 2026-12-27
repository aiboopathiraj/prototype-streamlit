"""Streamlit parent (``st.App``) with FastAPI mounted at ``/api``.

This is the reverse of ``api.py``: Streamlit owns ``/`` and a FastAPI app is
mounted under ``/api`` inside upstream ``st.App``, so Swagger UI is at
``/api/docs`` and the OpenAPI document at ``/api/openapi.json``. ``/healthz``,
security headers and the Safari < 18.4 browser-compat polyfill come from
``stx.standard_routes()`` / ``stx.standard_middleware()``.

Run it with Streamlit 1.60+ (``streamlit run`` auto-detects the top-level
``app = st.App(...)`` assignment through ASGI discovery; verified on 1.60.0,
1.67.0 and 1.69.0)::

    streamlit run asgi_app.py    # Community Cloud Main file = asgi_app.py
    python asgi_app.py           # self-contained launcher
    uvicorn asgi_app:app --port 8501

Then try::

    curl -s http://localhost:8501/api/health    # FastAPI route
    curl -s http://localhost:8501/api/items     # FastAPI route
    curl -i http://localhost:8501/healthz       # stx health JSON + headers
    # open http://localhost:8501/ for the showcase page
    # open http://localhost:8501/api/docs for Swagger UI

Why upstream ``st.App`` instead of ``stx.App``? Streamlit's ``streamlit run``
ASGI discovery recognises top-level ``st.App(...)`` but not ``stx.App(...)``;
``stx.standard_routes()`` and ``stx.standard_middleware()`` give plain
``st.App`` the same ``/healthz`` endpoint, security headers and browser-compat
shim that ``stx.App`` adds automatically.

The other two files stay untouched: ``app.py`` is the plain page script
(``streamlit run app.py`` is UI-only) and ``api.py`` is the FastAPI-parent
topology (``/docs`` Swagger, ``stx.App`` mounted at ``/``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st
import stx
from starlette.routing import Mount

APP = Path(__file__).resolve().with_name("app.py")


def _load_items() -> list[dict[str, Any]]:
    """Rows served by ``GET /api/items`` in the same shape as the showcase grid."""
    teams = ("Core", "Data", "Design", "Ops")
    return [
        {
            "name": f"Row {i + 1:02d}",
            "team": teams[i % len(teams)],
            "score": ((i * 37) % 100) + 1,
            "active": i % 3 != 0,
        }
        for i in range(12)
    ]


def _in_streamlit_script_run() -> bool:
    """True only when Streamlit executes this file as a page script."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:  # pragma: no cover - older Streamlit layout
        from streamlit.runtime.scriptrunner.script_run_context import (
            get_script_run_ctx,
        )
    try:
        return get_script_run_ctx(suppress_warning=True) is not None
    except TypeError:  # pragma: no cover - older Streamlit without the flag
        return get_script_run_ctx() is not None


if _in_streamlit_script_run():
    # If a `streamlit run` executes this file as a page script instead of
    # discovering the ASGI app, point at the supported launch commands
    # instead of trying to build st.App inside a script run.
    st.error(
        "This ASGI entrypoint needs Streamlit's `streamlit run` ASGI "
        "discovery (1.60+), `python asgi_app.py`, or "
        "`uvicorn asgi_app:app`."
    )
else:
    try:
        from fastapi import FastAPI
    except ImportError:  # pragma: no cover - FastAPI is optional for this file
        api = None
        routes: list[Any] = []
    else:
        api = FastAPI(title="stx showcase API (mounted in Streamlit)")

        @api.get("/health")
        def api_health() -> dict[str, Any]:
            return {"status": "ok", "rows": len(_load_items())}

        @api.get("/items")
        def api_items() -> dict[str, Any]:
            return {"items": _load_items()}

        # Mount under /api so FastAPI routes become /api/health and /api/items,
        # and its Swagger UI / OpenAPI document become /api/docs and
        # /api/openapi.json. Starlette's Mount does not run a mounted
        # sub-app's lifespan; this API has no startup/shutdown hooks.
        routes = [Mount("/api", app=api)]

    app = st.App(
        APP,
        routes=stx.standard_routes(routes),
        middleware=stx.standard_middleware(),
    )

    if __name__ == "__main__":
        app.run(
            config={
                "server.port": int(os.environ.get("PORT", "8501")),
                "server.address": "127.0.0.1",
            }
        )
