"""Streamlit parent (``st.App``) with the Agentic Log RCA FastAPI attached at ``/``.

Reverse topology of ``api.py``: Streamlit owns ``/`` and FastAPI runs beside it
via ``streamlit_app.mount("/", api)`` for both local uvicorn and Streamlit
Community Cloud (``Main file = asgi_app.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
import stx

from config import get_settings

APP = _ROOT / "app.py"


def _in_streamlit_script_run() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:  # pragma: no cover
        from streamlit.runtime.scriptrunner.script_run_context import get_script_run_ctx
    try:
        return get_script_run_ctx(suppress_warning=True) is not None
    except TypeError:  # pragma: no cover
        return get_script_run_ctx() is not None


if _in_streamlit_script_run():
    st.error(
        "This ASGI entrypoint needs Streamlit's `streamlit run` ASGI "
        "discovery (1.60+), `python asgi_app.py`, or `uvicorn asgi_app:app`."
    )
else:
    try:
        from api_docs import create_rag_api
    except ImportError:  # pragma: no cover
        api = None
    else:
        api = create_rag_api("Agentic Log RCA API (mounted in Streamlit)")

    streamlit_app = st.App(
        APP,
        routes=stx.standard_routes(),
        middleware=stx.standard_middleware(),
    )
    if api is not None:
        streamlit_app.mount("/", api)

    app = streamlit_app

    if __name__ == "__main__":
        cfg = get_settings()
        app.run(
            config={
                "server.port": cfg.port,
                "server.address": cfg.host,
            }
        )
