"""Page 3: API & BYOK — live Gemini BYOK key manager, FastAPI auth tokens, and endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
import stx

from rag_service import get_rag_service
from ui_shared import (
    activate_byok_key,
    active_byok_key,
    clear_byok_key,
    current_user,
    ensure_defaults,
    render_flash_toast,
)


def render_page() -> None:
    ensure_defaults()
    render_flash_toast()
    user = current_user()
    if user is None:
        st.warning("Sign in required.")
        return

    byok = active_byok_key()
    status = get_rag_service().status(api_key=byok)

    st.title("API, Auth & Gemini BYOK Setup")
    st.caption(
        "Verify and activate your personal Gemini API key (BYOK), copy your session Bearer token "
        "for FastAPI calls, and inspect live runtime telemetry."
    )

    stx.bento_grid(
        [
            {
                "title": "Active Key Source",
                "value": status["key_source"].upper(),
                "description": f"LLM: {status['llm_model']}",
                "tag": "BYOK" if status["byok_active"] else "Server/Offline",
                "icon": "sparkles",
                "accent": "success" if status["gemini_configured"] else "primary",
                "span": 2,
            },
            {
                "title": "Signed-In User",
                "value": user.username,
                "description": f"Role: {user.role}",
                "accent": "primary",
            },
            {
                "title": "Embeddings",
                "value": status["embedding_provider"],
                "description": f"{status['embedding_dim']}d ({status['total_chunks']} chunks)",
                "accent": "accent",
            },
        ],
        key="setup_bento",
    )

    c1, c2 = st.columns(2)
    with c1:
        stx.card(
            "1. Bring Your Own Gemini Key (BYOK)",
            subtitle="Live-verified against Google Gemini API",
            body=(
                "Your personal key stays strictly inside your session memory and powers both "
                "semantic chunk embeddings (`gemini-embedding-001`) and LangGraph reasoning (`gemini-2.5-flash`)."
            ),
            items=[
                {"label": "Current Status", "value": "BYOK Active" if status["byok_active"] else "Not set in session"},
                {"label": "Required Role", "value": "analyst or admin"},
            ],
            badge="Live Verified" if status["byok_active"] else "Optional",
            badge_variant="success",
            icon="key",
            key="setup_card_env",
        )
        if user.can("byok:use"):
            with st.form("setup_byok_form"):
                entered_key = st.text_input(
                    "Personal Gemini API Key",
                    value=st.session_state.get("byok_gemini_key", ""),
                    type="password",
                    placeholder="Paste your key from Google AI Studio...",
                )
                verify_btn = st.form_submit_button("Verify & Activate BYOK", type="primary", use_container_width=True)
                clear_btn = st.form_submit_button("Clear Session Key", use_container_width=True)
                if verify_btn:
                    res = activate_byok_key(entered_key)
                    if res.get("valid"):
                        st.success(res["detail"])
                        st.rerun()
                    else:
                        st.error(res.get("error", "Invalid Gemini API key."))
                elif clear_btn:
                    clear_byok_key()
                    st.rerun()
        stx.link_button(
            "Get Free Gemini Key (Google AI Studio)",
            "https://aistudio.google.com/apikey",
            icon="external-link",
            key="setup_link_aistudio",
        )

    with c2:
        stx.card(
            "2. Authenticated FastAPI + BYOK Endpoints",
            subtitle="JWT Bearer Auth + RBAC + X-Gemini-Api-Key header",
            body=(
                "Pass your Bearer token from `/api/auth/login` in `Authorization: Bearer <token>` and "
                "optionally include `X-Gemini-Api-Key: <your_key>` for BYOK API calls. "
                "Swagger UI runs at `/docs` locally and `/~/+/docs` on Community Cloud."
            ),
            items=[
                "POST /api/auth/login — obtain Bearer token",
                "POST /api/byok/verify — test X-Gemini-Api-Key live",
                "POST /api/rca — Agentic RCA (analyst/admin)",
                "GET  /api/auth/users — user & audit management (admin)",
            ],
            badge="RBAC Protected",
            badge_variant="success",
            icon="rocket",
            key="setup_card_api",
        )
        token = st.session_state.get("auth_token") or "<obtain-via-POST-/api/auth/login>"
        st.code(
            f'curl -s -X POST http://127.0.0.1:8501/api/rca \\\n'
            f'  -H "Authorization: Bearer {token}" \\\n'
            f'  -H "X-Gemini-Api-Key: YOUR_GEMINI_KEY" \\\n'
            f'  -H "Content-Type: application/json" \\\n'
            f'  -d \'{{"question": "Why are payment failures increasing?"}}\'',
            language="bash",
        )

    stx.separator(label="Live Runtime Status JSON", key="setup_sep_status")
    stx.json_viewer(status, title="GET /api/status payload", key="setup_json_status")


render_page()
