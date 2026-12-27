"""Page 3: API & Setup — Gemini Free API key setup, Streamlit Cloud guide, and FastAPI docs."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
import stx

from rag_service import get_rag_service
from ui_shared import ensure_defaults, render_flash_toast


def render_page() -> None:
    ensure_defaults()
    render_flash_toast()
    status = get_rag_service().status()

    st.title("API & Gemini Setup Guide")
    st.caption(
        "Everything needed to connect your free Google Gemini API key locally or on "
        "Streamlit Community Cloud, plus live FastAPI endpoints."
    )

    stx.bento_grid(
        [
            {
                "title": "Gemini LLM",
                "value": status["llm_model"],
                "description": f"Provider: {status['llm_provider']}",
                "tag": "Active" if status["gemini_configured"] else "Offline",
                "icon": "sparkles",
                "accent": "success" if status["gemini_configured"] else "primary",
                "span": 2,
            },
            {
                "title": "Embeddings",
                "value": status["embedding_provider"],
                "description": f"{status['embedding_model']} ({status['embedding_dim']}d)",
                "accent": "primary",
            },
            {
                "title": "Vector Engine",
                "value": "FAISS" if status["faiss_enabled"] else "NumPy",
                "description": f"{status['total_chunks']} chunks indexed",
                "accent": "accent",
            },
        ],
        key="setup_bento",
    )

    c1, c2 = st.columns(2)
    with c1:
        stx.card(
            "1. Connect Free Gemini API Key",
            subtitle="Takes less than 60 seconds",
            body=(
                "1) Create a free API key in Google AI Studio. "
                "2) Locally: copy `.env.example` to `.env` and set `GEMINI_API_KEY=AIza...`. "
                "3) On Streamlit Community Cloud: open App Settings -> Secrets and paste `GEMINI_API_KEY = \"AIza...\"`."
            ),
            items=[
                {"label": "LLM Default", "value": "gemini-2.5-flash"},
                {"label": "Embedding Default", "value": "gemini-embedding-001 (384d)"},
            ],
            badge="Free Tier Ready",
            badge_variant="success",
            icon="key",
            key="setup_card_env",
        )
        stx.link_button(
            "Get Free Gemini Key (Google AI Studio)",
            "https://aistudio.google.com/apikey",
            icon="external-link",
            key="setup_link_aistudio",
        )

    with c2:
        stx.card(
            "2. FastAPI + Swagger UI Endpoints",
            subtitle="Served on the exact same port via ASGI mount",
            body=(
                "Locally Swagger UI runs at `/docs` and OpenAPI JSON at `/openapi.json`. "
                "On Streamlit Community Cloud, prefix routes with `/~/+/` (for example `/~/+/docs` and `/~/+/api/health`)."
            ),
            items=[
                "GET  /api/health — health & Gemini status",
                "GET  /api/status — global metrics & transitions",
                "POST /api/ingest/logs — stream custom logs",
                "POST /api/retrieve — pre-filtered hybrid search",
                "POST /api/rca — run iterative LangGraph agent",
            ],
            badge="FastAPI Mounted",
            badge_variant="success",
            icon="rocket",
            key="setup_card_api",
        )

    stx.separator(label="Live Runtime Status JSON", key="setup_sep_status")
    stx.json_viewer(status, title="GET /api/status payload", key="setup_json_status")


render_page()
