"""Streamlit parent (``st.App``) with FastAPI mounted beside it at ``/``.

This is the reverse of ``api.py``: Streamlit owns ``/`` and a FastAPI app is
attached with ``streamlit_app.mount("/", api)`` inside upstream ``st.App``.
Streamlit keeps ``/``, its internals and static assets; FastAPI serves its
own routes beside it: ``/api/health``, ``/api/items``, Swagger UI at ``/docs``
and the OpenAPI document at ``/openapi.json`` -- the same public URLs as
``api.py`` when served at the root. ``/healthz``, security headers and the
Safari < 18.4 browser-compat polyfill come from ``stx.standard_routes()`` /
``stx.standard_middleware()``. On Streamlit Community Cloud the public ``/``
is the Cloud shell and the app is proxied under ``/~/+/`` (prefix stripped
before reaching the app), so use
``https://<app>.streamlit.app/~/+/docs`` for Swagger UI and
``/~/+/api/health`` for FastAPI; ``api_docs.py`` derives the prefix from the
docs page URL so "Try it out" works at both ``/docs`` and ``/~/+/docs``.

Run it with Streamlit 1.60+ (``streamlit run`` auto-detects the top-level
``streamlit_app = st.App(...)`` assignment through ASGI discovery; verified on
1.60.0, 1.67.0 and 1.69.0)::

    streamlit run asgi_app.py    # Community Cloud Main file = asgi_app.py
    python asgi_app.py           # self-contained launcher
    uvicorn asgi_app:app --port 8501

Then try::

    curl -s http://localhost:8501/api/health    # FastAPI route
    curl -s http://localhost:8501/api/items     # FastAPI route
    curl -i http://localhost:8501/healthz       # stx health JSON + headers
    # open http://localhost:8501/ for the showcase page
    # open http://localhost:8501/docs for Swagger UI

Why upstream ``st.App`` instead of ``stx.App``? Streamlit's ``streamlit run``
ASGI discovery recognises top-level ``st.App(...)`` but not ``stx.App(...)``;
``stx.standard_routes()`` and ``stx.standard_middleware()`` give plain
``st.App`` the same ``/healthz`` endpoint, security headers and browser-compat
shim that ``stx.App`` adds automatically, and importing ``stx`` adds
``.mount()`` to plain ``st.App``.

``app.py`` carries the same Streamlit-parent topology as its own dual-mode
entrypoint (page script + ASGI wrapper); ``api.py`` is the symmetric
FastAPI-parent topology using ``api.mount("/", streamlit_app)``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st
import stx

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
        # Importing api_docs imports FastAPI too, so this stays optional.
        from api_docs import create_api
    except ImportError:  # pragma: no cover - FastAPI is optional for this file
        api = None
    else:
        api = create_api("stx showcase API (mounted in Streamlit)")

        @api.get("/api/health")
        def api_health() -> dict[str, Any]:
            return {"status": "ok", "rows": len(_load_items())}

        @api.get("/api/items")
        def api_items() -> dict[str, Any]:
            return {"items": _load_items()}

    streamlit_app = st.App(
        APP,
        routes=stx.standard_routes(),
        middleware=stx.standard_middleware(),
    )
    if api is not None:
        # Symmetric with api.mount("/", streamlit_app) in api.py. Streamlit
        # keeps "/" and its internals; FastAPI serves its routes beside it.
        streamlit_app.mount("/", api)

    # Alias for `uvicorn asgi_app:app`; `streamlit run` ASGI discovery finds
    # the preferred `streamlit_app` assignment directly.
    app = streamlit_app

    if __name__ == "__main__":
        app.run(
            config={
                "server.port": int(os.environ.get("PORT", "8501")),
                "server.address": "127.0.0.1",
            }
        )
