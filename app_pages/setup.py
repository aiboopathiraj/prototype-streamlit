"""Page 3: API & BYOK — multi-provider BYOK (Gemini, Groq, OpenRouter), Bearer tokens, endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
import stx

from auth import DEFAULT_PROVIDER_MODELS, SUPPORTED_BYOK_PROVIDERS
from rag_service import get_rag_service
from ui_shared import (
    activate_byok_key,
    active_byok_config,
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

    byok_key, byok_prov, byok_model = active_byok_config()
    status = get_rag_service().status(api_key=byok_key, provider=byok_prov, model=byok_model)

    st.title("API, Auth & Multi-Provider BYOK")
    st.caption(
        "Use your own free-tier API key from Google Gemini, Groq, or OpenRouter (BYOK), "
        "copy your session Bearer token, and inspect live runtime telemetry."
    )

    stx.bento_grid(
        [
            {
                "title": "Active LLM",
                "value": f"{status['llm_provider'].upper()} · {status['llm_model']}",
                "description": f"Key Source: {status['key_source']}",
                "tag": "BYOK" if status["byok_active"] else ("Server" if status["llm_configured"] else "Offline"),
                "icon": "sparkles",
                "accent": "success" if status["llm_configured"] else "primary",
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
            "1. Bring Your Own API Key (BYOK)",
            subtitle="Supports Gemini, Groq, and OpenRouter",
            body=(
                "Select Gemini (`gemini-2.5-flash`), Groq (`llama-3.1-8b-instant`), or OpenRouter "
                "(`openrouter/free`). Groq and OpenRouter run zero-rate-limit local BM25+hashing retrieval "
                "so you never hit Gemini's 30k TPM embedding cap."
            ),
            items=[
                {"label": "Active Mode", "value": f"{status['llm_provider']} ({status['key_source']})"},
                {"label": "Required Role", "value": "analyst or admin"},
            ],
            badge="Live Verified" if status["byok_active"] else "Optional",
            badge_variant="success",
            icon="key",
            key="setup_card_env",
        )
        if user.can("byok:use"):
            prov_list = list(SUPPORTED_BYOK_PROVIDERS)
            cur_prov = st.session_state.get("byok_provider", "gemini")
            if cur_prov not in prov_list:
                cur_prov = "gemini"
            with st.form("setup_byok_form"):
                sel_provider = st.selectbox(
                    "Provider",
                    options=prov_list,
                    index=prov_list.index(cur_prov),
                )
                sel_model = st.text_input(
                    "Model Override (leave blank for default)",
                    value=st.session_state.get("byok_model", ""),
                    placeholder=DEFAULT_PROVIDER_MODELS[sel_provider],
                )
                entered_key = st.text_input(
                    f"{sel_provider.title()} API Key",
                    value=st.session_state.get("byok_gemini_key", ""),
                    type="password",
                    placeholder=f"Paste your {sel_provider} key...",
                )
                verify_btn = st.form_submit_button("Verify & Activate BYOK", type="primary", use_container_width=True)
                clear_btn = st.form_submit_button("Clear Session Key", use_container_width=True)
                if verify_btn:
                    res = activate_byok_key(entered_key, provider=sel_provider, model=sel_model)
                    if res.get("valid"):
                        st.success(res["detail"])
                        if res.get("warning"):
                            st.info(res["warning"])
                        st.rerun()
                    else:
                        st.error(res.get("error", "Invalid API key."))
                elif clear_btn:
                    clear_byok_key()
                    st.rerun()

        stx.link_button("Google AI Studio (Gemini)", "https://aistudio.google.com/apikey", icon="external-link", key="setup_link_gemini")
        stx.link_button("Groq Console (Free Tier)", "https://console.groq.com/keys", icon="external-link", key="setup_link_groq")
        stx.link_button("OpenRouter Keys (:free)", "https://openrouter.ai/keys", icon="external-link", key="setup_link_openrouter")

    with c2:
        stx.card(
            "2. Authenticated FastAPI + Multi-Provider BYOK",
            subtitle="JWT Auth (query token on Cloud / Bearer locally) + RBAC + BYOK",
            body=(
                "Community Cloud's edge proxy strips `Authorization` and custom `X-*` headers, so on `/~/+/` "
                "Swagger UI and API clients pass the JWT as `?access_token=<jwt>` (Swagger does this automatically "
                "after Authorize). Locally use `Authorization: Bearer <token>` or `X-Auth-Token`."
            ),
            items=[
                "POST /api/auth/login — obtain session JWT token",
                "POST /api/byok/verify — live test Gemini / Groq / OpenRouter key",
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
            f'# Local: -H "Authorization: Bearer <token>" (or X-Auth-Token).\n'
            f'# On Streamlit Community Cloud append ?access_token=<token> instead of headers.\n'
            f'# BYOK on Cloud: enter your key in the sidebar field (X-LLM-* headers are stripped there).\n'
            f'curl -s -X POST "http://127.0.0.1:8501/api/rca?access_token={token}" \\\n'
            f'  -H "Content-Type: application/json" \\\n'
            f'  -d \'{{"question": "Why are payment failures increasing?"}}\'',
            language="bash",
        )

    stx.separator(label="Live Runtime Status JSON", key="setup_sep_status")
    stx.json_viewer(status, title="GET /api/status payload", key="setup_json_status")


render_page()
