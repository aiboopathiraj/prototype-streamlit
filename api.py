"""FastAPI-parent topology: Agentic Log RCA API beside Streamlit via ``stx.App``.

Mounts the Streamlit page (``app.py``) at ``/`` behind FastAPI so FastAPI owns
routing and lifespan while serving all ``/api/*`` endpoints, prefix-aware
Swagger UI (``/docs`` and ``/~/+/docs``), ReDoc (``/redoc``), and ``/healthz``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import stx

from config import get_settings

APP = _ROOT / "app.py"
streamlit_app = stx.App(APP)

try:
    from api_docs import create_rag_api
except ImportError:  # pragma: no cover
    api = None
else:
    api = create_rag_api("Agentic Log RCA API", lifespan=streamlit_app.lifespan())
    api.mount("/", streamlit_app)


def run() -> None:
    cfg = get_settings()
    if api is None:
        streamlit_app.run(config={"server.port": cfg.port, "server.address": cfg.host})
        return
    import uvicorn

    uvicorn.run(api, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    run()
