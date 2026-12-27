"""FastAPI-parent topology: FastAPI API beside the showcase, served through ``stx.App``.

Mounts the Streamlit page (``app.py``) at ``/`` behind FastAPI, adding
``/api/health``, ``/api/items``, Swagger UI (``/docs``), ``/healthz`` and
``stx.App``'s security headers + Safari < 18.4 browser-compat polyfill.

The reverse topology lives in ``asgi_app.py`` (and ``app.py``): upstream
``st.App`` owns ``/`` and FastAPI is attached with
``streamlit_app.mount("/", api)``, exposing the same public URLs
(``/api/health``, ``/api/items``, Swagger UI at ``/docs``).

Works in all deployment styles:

* **Streamlit Community Cloud / ``streamlit run`` (Streamlit 1.60+; verified
  on 1.60.0, 1.67.0 and 1.69.0):** set the app's Main file to ``api.py`` and
  install ``requirements.txt``. ``streamlit run api.py`` detects the top-level
  FastAPI app and serves this ASGI app with uvicorn on its single port, so the
  Streamlit UI, ``/api/*``, ``/docs`` and ``/healthz`` are all available.
  Community Cloud exposes the app under its ``/~/+/`` iframe prefix (the
  public ``/`` is the Cloud shell), so use
  ``https://<app>.streamlit.app/~/+/docs`` for Swagger UI and
  ``/~/+/api/health`` for FastAPI; ``api_docs.py`` makes Swagger UI and its
  "Try it out" requests prefix-aware. ``streamlit run app.py`` serves the same
  Streamlit-parent full stack through its own
  ``streamlit_app.mount("/", api)`` call.
* **Self-hosted (EC2, Docker, local):** run ``python api.py``, ``python
  app.py`` or ``uvicorn api:api --port 8501`` with ``requirements-api.txt``.

Then try::

    curl -i http://localhost:8501/healthz       # stx.App health JSON
    curl -s http://localhost:8501/api/health    # FastAPI route
    curl -s http://localhost:8501/api/items     # FastAPI route
    # open http://localhost:8501/ for the showcase page
    # open http://localhost:8501/docs for Swagger UI

``app.py`` is both the Streamlit page script and the Streamlit-parent
entrypoint; this module wraps that same script path in ``stx.App`` and
mounts it on FastAPI with ``api.mount("/", streamlit_app)``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import stx

APP = Path(__file__).resolve().with_name("app.py")
streamlit_app = stx.App(APP)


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


try:
    # Importing api_docs imports FastAPI too, so this stays optional.
    from api_docs import create_api
except ImportError:  # pragma: no cover - FastAPI is optional for this file
    api = None
else:
    api = create_api("stx showcase API", lifespan=streamlit_app.lifespan())

    @api.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {"status": "ok", "rows": len(_load_items())}

    @api.get("/api/items")
    def api_items() -> dict[str, Any]:
        return {"items": _load_items()}

    # Mount last so the FastAPI routes above keep precedence and every other
    # path reaches stx.App (including its /healthz endpoint and headers).
    api.mount("/", streamlit_app)


def run() -> None:
    """Serve the composed app (FastAPI if installed, otherwise Streamlit only)."""
    port = int(os.environ.get("PORT", "8501"))
    if api is None:
        streamlit_app.run(config={"server.port": port, "server.address": "127.0.0.1"})
        return
    import uvicorn

    uvicorn.run(api, host="127.0.0.1", port=port)


if __name__ == "__main__":
    run()
