"""FastAPI API beside the showcase, served through ``stx.App``.

**Self-hosted only (EC2, Docker, local).** Streamlit Community Cloud runs
``streamlit run app.py`` and only serves the Streamlit UI: it never executes
this module, so the FastAPI routes (``/api/*``), Swagger UI (``/docs``),
``/healthz`` and ``stx.App``'s browser-compat shim are not available there.
Use plain ``app.py`` + ``requirements.txt`` for Community Cloud.

Run the composed FastAPI app with ``requirements-api.txt`` installed::

    uvicorn api:api --port 8501
    # or
    python api.py

Then try::

    curl -i http://localhost:8501/healthz       # stx.App health JSON
    curl -s http://localhost:8501/api/health    # FastAPI route
    curl -s http://localhost:8501/api/items     # FastAPI route
    # open http://localhost:8501/ for the showcase page

``app.py`` stays a plain Streamlit script, so ``streamlit run app.py`` keeps
working without warnings. This module wraps that script path in ``stx.App``
and mounts it on FastAPI.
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
    from fastapi import FastAPI
except ImportError:  # pragma: no cover - FastAPI is optional for this file
    api = None
else:
    api = FastAPI(title="stx showcase API", lifespan=streamlit_app.lifespan())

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
