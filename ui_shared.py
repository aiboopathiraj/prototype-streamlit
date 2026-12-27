"""Shared Streamlit + streamlit-stx session state, Auth/RBAC gate, BYOK, and sidebar chrome."""

from __future__ import annotations

import inspect
from datetime import datetime
from typing import Any, Optional

import streamlit as st
import stx

from auth import (
    DEFAULT_PROVIDER_MODELS,
    SUPPORTED_BYOK_PROVIDERS,
    AuthenticatedUser,
    AuthError,
    get_auth_manager,
    verify_provider_api_key,
)
from config import get_settings
from rag_service import get_rag_service

PROMPT_PRESETS = [
    {
        "label": "Payment post-deploy spike",
        "value": "Why are payment failures increasing after the latest deployment?",
        "description": "Compare pre/post-deploy windows for payment-service",
    },
    {
        "label": "Downstream card-processor traces",
        "value": "Which downstream dependency or upstream caller is impacted across traces?",
        "description": "Follow correlated trace_ids and error signatures",
    },
    {
        "label": "DB pool exhaustion",
        "value": "Are there DB connection pool exhausted errors and when did they start?",
        "description": "Hybrid BM25 + semantic search for pool saturation",
    },
    {
        "label": "Cross-service health scan",
        "value": "Compare error rates across order, auth, inventory, and payment services",
        "description": "Evaluate service-wide regression scope",
    },
]

SAMPLE_LOGS = {
    "jsonl": (
        '{"timestamp":"2027-01-28T10:00:00+00:00","service":"checkout-api","level":"ERROR","trace_id":"tr-901","message":"Upstream timeout calling payment-service after 3200ms","deploy_version":"v2.4.1"}\n'
        '{"timestamp":"2027-01-28T10:00:02+00:00","service":"payment-service","level":"ERROR","trace_id":"tr-901","message":"Circuit breaker OPEN for downstream service card-processor","deploy_version":"v2.4.1"}'
    ),
    "json_array": (
        "[\n"
        '  {"timestamp":"2027-01-28T10:05:00+00:00","service":"auth-service","level":"WARN","trace_id":"tr-902","message":"JWKS key cache refresh took 890ms","deploy_version":"v2.4.1"},\n'
        '  {"timestamp":"2027-01-28T10:05:03+00:00","service":"auth-service","level":"ERROR","trace_id":"tr-902","message":"TokenSignatureException validating session token","deploy_version":"v2.4.1"}\n'
        "]"
    ),
    "text": (
        "[2027-01-28T10:10:00+00:00] WARN order-service: Retrying inventory reserve call\n"
        "[2027-01-28T10:10:04+00:00] ERROR inventory-service: DB connection pool exhausted (active=50, max=50)"
    ),
}

DEFAULTS: dict[str, Any] = {
    "auth_username": None,
    "auth_token": None,
    "byok_provider": "gemini",
    "byok_model": "",
    "byok_gemini_key": "",
    "byok_verified_detail": None,
    "byok_error": None,
    "rca_question": "Why are payment failures increasing after the latest deployment?",
    "rca_strategy": "tumbling",
    "rca_n_events": 1000,
    "rca_bucket_seconds": 10,
    "rca_max_iters": 3,
    "rca_top_k": 6,
    "rca_search_query": "payment timeout card-processor",
    "rca_search_service": "all",
    "rca_search_results": None,
    "rca_custom_logs": SAMPLE_LOGS["text"],
    "rca_custom_service": "checkout-api",
    "rca_custom_version": "v2.4.1",
    "rca_ingest_report": None,
    "rca_ingest_error": None,
    "rca_result": None,
    "rca_selected_chunk": None,
    "rca_flash": False,
    "rca_last_action": "ready",
}

_CLEAN_SHELL_CSS = """
<style>
/* Keep sidebar collapse/expand control functional while removing top navbar clutter */
[data-testid="stDecoration"],
[data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"],
#MainMenu {
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
}
/* Prevent table cell text overlay and keep short datetimes crisp */
[data-testid="stDataFrame"] td,
[data-testid="stDataFrame"] th {
    white-space: nowrap !important;
}
.block-container {
    padding-top: 1.5rem !important;
}
</style>
"""


def apply_supabase_dark_theme() -> None:
    """Enforce a single Supabase Dark theme without exposing a theme switcher."""
    theme_candidates: list[str] = []
    for attr in ("THEMES", "themes", "AVAILABLE_THEMES"):
        raw = getattr(stx, attr, None)
        if isinstance(raw, (dict, list, tuple, set)):
            names = list(raw.keys()) if isinstance(raw, dict) else list(raw)
            for name in names:
                low = str(name).lower()
                if "supabase" in low and "dark" in low:
                    theme_candidates.insert(0, str(name))
                elif "supabase" in low:
                    theme_candidates.append(str(name))

    theme_candidates.extend(["supabase-dark", "supabase_dark", "supabase", "nord"])
    seen: set[str] = set()
    ordered = [t for t in theme_candidates if not (t in seen or seen.add(t))]

    setup_params: set[str] = set()
    try:
        setup_params = set(inspect.signature(stx.setup).parameters.keys())
    except Exception:
        pass

    for candidate in ordered:
        try:
            kwargs: dict[str, Any] = {"theme": candidate}
            if "mode" in setup_params:
                kwargs["mode"] = "dark"
            elif "appearance" in setup_params:
                kwargs["appearance"] = "dark"
            stx.setup(**kwargs)
            break
        except Exception:
            continue

    st.markdown(_CLEAN_SHELL_CSS, unsafe_allow_html=True)


def format_short_dt(iso_ts: Optional[str]) -> str:
    """Format ISO timestamps strictly as `DD/MM/YYYYTHH:MM:SS` for compact grid columns."""
    if not iso_ts:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
        return dt.strftime("%d/%m/%YT%H:%M:%S")
    except ValueError:
        return str(iso_ts)[:19]


def truncate_text(text: str, limit: int = 58) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def ensure_defaults() -> None:
    """Populate session state defaults once per user session."""
    for key, val in DEFAULTS.items():
        st.session_state.setdefault(key, val)


def flash_message(message: str) -> None:
    st.session_state["rca_last_action"] = message
    st.session_state["rca_flash"] = True


def render_flash_toast() -> None:
    if st.session_state.get("rca_flash"):
        stx.toast(
            f"{st.session_state['rca_last_action']}",
            title="Done",
            variant="success",
            duration=5,
            key="rca_toast",
        )
        st.session_state["rca_flash"] = False


def current_user() -> Optional[AuthenticatedUser]:
    """Return the verified current AuthenticatedUser for this Streamlit session."""
    ensure_defaults()
    settings = get_settings()
    if not settings.auth_enabled:
        return AuthenticatedUser(
            id=0,
            username="local-admin",
            email="",
            role="admin",
            is_active=True,
            created_at="",
        )
    username = st.session_state.get("auth_username")
    if not username:
        return None
    user = get_auth_manager().get_user(str(username))
    if not user or not user.is_active:
        logout_user()
        return None
    return user


def logout_user() -> None:
    for key in (
        "auth_username",
        "auth_token",
        "byok_provider",
        "byok_model",
        "byok_gemini_key",
        "byok_verified_detail",
        "byok_error",
        "rca_result",
    ):
        st.session_state[key] = DEFAULTS[key]


def active_byok_config() -> tuple[Optional[str], Optional[str], Optional[str]]:
    user = current_user()
    if not user or not user.can("byok:use"):
        return None, None, None
    key = str(st.session_state.get("byok_gemini_key") or "").strip()
    if not key:
        return None, None, None
    provider = str(st.session_state.get("byok_provider") or "gemini").strip().lower()
    model = str(st.session_state.get("byok_model") or "").strip() or None
    return key, provider, model


def active_byok_key() -> Optional[str]:
    key, _prov, _model = active_byok_config()
    return key


def activate_byok_key(
    raw_key: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> dict[str, Any]:
    """Verify a user's personal Gemini, Groq, or OpenRouter key live and bind it to session."""
    user = current_user()
    if not user or not user.can("byok:use"):
        err = "Your role does not permit BYOK keys (requires analyst or admin)."
        st.session_state["byok_error"] = err
        return {"valid": False, "error": err}

    target_provider = (provider or st.session_state.get("byok_provider") or "gemini").strip().lower()
    target_model = (model if model is not None else str(st.session_state.get("byok_model") or "")).strip() or None
    cleaned = raw_key.strip()

    res = verify_provider_api_key(target_provider, cleaned, model_name=target_model)
    if res.get("valid"):
        st.session_state["byok_provider"] = target_provider
        st.session_state["byok_model"] = target_model or ""
        st.session_state["byok_gemini_key"] = cleaned
        st.session_state["byok_verified_detail"] = res["detail"]
        st.session_state["byok_error"] = None
        get_rag_service().status(api_key=cleaned, provider=target_provider, model=target_model)
        get_auth_manager().log_audit(user.username, "byok:activate", f"Activated verified {target_provider} BYOK key")
        flash_message(f"BYOK {target_provider.upper()} key verified and activated")
    else:
        st.session_state["byok_error"] = res.get("error", "Verification failed.")
    return res


def clear_byok_key() -> None:
    st.session_state["byok_gemini_key"] = ""
    st.session_state["byok_model"] = ""
    st.session_state["byok_verified_detail"] = None
    st.session_state["byok_error"] = None
    flash_message("Cleared session BYOK key")


def render_auth_gate() -> Optional[AuthenticatedUser]:
    """Render login / signup screen when unauthenticated; return user once signed in."""
    ensure_defaults()
    user = current_user()
    if user is not None:
        return user

    auth = get_auth_manager()
    settings = get_settings()
    no_users_yet = auth.user_count() == 0

    about_col, login_col = st.columns((1, 3), gap="large")

    with about_col:
        stx.card(
            "About Agentic Log RCA",
            subtitle="Real-Time Streaming Root-Cause Analysis",
            body=(
                "Turns high-volume application logs into compact semantic windows, "
                "runs pre-filtered hybrid Vector + BM25 search, and loops through an "
                "iterative LangGraph reflection agent to pinpoint deployment regressions."
            ),
            items=[
                {"label": "Pipeline", "value": "Stream -> Window -> Hybrid -> LangGraph"},
                {"label": "LLM / BYOK", "value": "Gemini · Groq · OpenRouter"},
                {"label": "Security", "value": "RBAC (Viewer / Analyst / Admin)"},
                {"label": "API Docs", "value": "FastAPI + Swagger UI (/docs)"},
            ],
            footer="Supabase Dark · Single-Port Streamlit + FastAPI",
            badge="Production Ready",
            badge_variant="success",
            icon="sparkles",
            key="auth_about_card",
        )

    with login_col:
        st.title("Agentic Log RCA · Workspace Sign In")
        st.caption("Authenticate to investigate incidents, search log windows, or plug in your personal BYOK key.")

        stx.bento_grid(
            [
                {
                    "title": "Iterative Agent",
                    "value": "LangGraph",
                    "description": "Self-correcting retrieval + clue tracing",
                    "tag": "Agentic RAG",
                    "accent": "success",
                },
                {
                    "title": "Hybrid Search",
                    "value": "Vector + BM25",
                    "description": "Pre-filtered RRF ranking",
                    "accent": "primary",
                },
                {
                    "title": "Multi-Provider BYOK",
                    "value": "3 Providers",
                    "description": "Gemini, Groq & OpenRouter",
                    "accent": "accent",
                },
            ],
            key="auth_hero_bento",
        )

        if no_users_yet:
            stx.alert(
                "First-Time Setup: Create Admin Account",
                description="No users exist yet. Register the initial account below to become the workspace Admin.",
                variant="info",
                key="auth_bootstrap_alert",
            )

        tab_labels = ["Create Admin Account"] if no_users_yet else (
            ["Sign In", "Sign Up"] if settings.auth_allow_signup else ["Sign In"]
        )
        tabs = st.tabs(tab_labels)

        if not no_users_yet:
            with tabs[0]:
                with st.form("login_form", clear_on_submit=False):
                    u_in = st.text_input("Username", placeholder="Enter username", key="login_username")
                    p_in = st.text_input("Password", type="password", placeholder="Enter password", key="login_password")
                    submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                    if submitted:
                        try:
                            authed = auth.authenticate(u_in, p_in)
                            st.session_state["auth_username"] = authed.username
                            st.session_state["auth_token"] = auth.issue_token(authed)
                            st.rerun()
                        except AuthError as exc:
                            st.error(str(exc))

        if no_users_yet or settings.auth_allow_signup:
            signup_tab = tabs[0] if no_users_yet else tabs[1]
            with signup_tab:
                with st.form("signup_form", clear_on_submit=False):
                    su_user = st.text_input("Username (min 3 chars)", placeholder="e.g. alice", key="signup_username")
                    su_email = st.text_input("Email (optional)", placeholder="alice@company.com", key="signup_email")
                    su_pw1 = st.text_input("Password (min 8 chars)", type="password", key="signup_pw1")
                    su_pw2 = st.text_input("Confirm Password", type="password", key="signup_pw2")
                    submit_btn = "Create Admin & Enter" if no_users_yet else f"Create Account ({settings.auth_default_signup_role})"
                    reg = st.form_submit_button(submit_btn, type="primary", use_container_width=True)
                    if reg:
                        if su_pw1 != su_pw2:
                            st.error("Passwords do not match.")
                        else:
                            try:
                                created = auth.register_user(su_user, su_pw1, email=su_email)
                                st.session_state["auth_username"] = created.username
                                st.session_state["auth_token"] = auth.issue_token(created)
                                st.rerun()
                            except (AuthError, ValueError) as exc:
                                st.error(str(exc))
    return None


def run_investigation(question: str) -> None:
    """Execute the LangGraph Agentic RCA loop respecting RBAC and session BYOK."""
    user = current_user()
    if not user or not user.can("rag:investigate"):
        flash_message("Permission denied: analyst or admin role required for RCA.")
        return

    svc = get_rag_service()
    byok_key, byok_prov, byok_model = active_byok_config()
    res = svc.investigate(
        question=question.strip() or DEFAULTS["rca_question"],
        max_iterations=int(st.session_state["rca_max_iters"]),
        top_k=int(st.session_state["rca_top_k"]),
        api_key=byok_key,
        provider=byok_prov,
        model=byok_model,
    )
    get_auth_manager().log_audit(
        user.username,
        "rag:investigate",
        f"provider={res['llm_provider']} byok={res['byok_active']} question={res['question'][:60]}",
    )
    st.session_state["rca_result"] = res
    st.session_state["rca_selected_chunk"] = None
    flash_message(f"RCA finished in {res['elapsed_ms']}ms ({res['iterations_executed']} steps)")


def inspect_chunk_from_row(payload: dict) -> None:
    """Load full log events for a clicked `stx.data_grid` row."""
    row = payload.get("row", {}) if isinstance(payload, dict) else {}
    chunk_id = row.get("chunk_id")
    if not chunk_id:
        return
    svc = get_rag_service()
    for chunk in svc.index.chunks:
        if chunk.chunk_id == chunk_id:
            st.session_state["rca_selected_chunk"] = chunk.to_dict(include_events=True)
            break


def _cb_max_iters(value: float) -> None:
    st.session_state["rca_max_iters"] = int(value)


def _cb_top_k(value: float) -> None:
    st.session_state["rca_top_k"] = int(value)


def _cb_reset_stream(_value: bool = True) -> None:
    user = current_user()
    if not user or not user.can("stream:rebuild"):
        flash_message("Admin permission required to reset the stream.")
        return
    svc = get_rag_service()
    info = svc.rebuild_simulated_stream(
        n_events=int(st.session_state["rca_n_events"]),
        strategy=str(st.session_state["rca_strategy"]),
        bucket_seconds=int(st.session_state["rca_bucket_seconds"]),
        seed=42,
    )
    get_auth_manager().log_audit(user.username, "stream:rebuild", "Reset demo stream from sidebar")
    st.session_state["rca_result"] = None
    st.session_state["rca_selected_chunk"] = None
    st.session_state["rca_search_results"] = None
    flash_message(f"Rebuilt {info['total_chunks']} chunks from {info['raw_events_count']} events")


def render_sidebar(user: AuthenticatedUser) -> dict[str, Any]:
    """Render shared expandable sidebar chrome with user profile, multi-provider BYOK, and tuning."""
    ensure_defaults()
    byok, byok_prov, byok_model = active_byok_config()
    status = get_rag_service().status(api_key=byok, provider=byok_prov, model=byok_model)

    with st.sidebar:
        st.caption("AGENTIC LOG RCA · SUPABASE DARK")
        role_upper = user.role.upper()
        st.markdown(f"**{user.username}** · `{role_upper}`")
        if st.button("Sign Out", key="sb_signout", use_container_width=True):
            logout_user()
            st.rerun()

        st.divider()
        if status["byok_active"] and status["llm_configured"]:
            stx.badge(
                f"BYOK {status['llm_provider'].upper()} ({status['llm_model']})",
                variant="success",
                dot=True,
                key="sb_badge",
            )
        elif status["llm_configured"]:
            stx.badge(
                f"Server {status['llm_provider'].upper()} ({status['llm_model']})",
                variant="success",
                dot=True,
                key="sb_badge",
            )
        else:
            stx.badge("Offline Demo Mode", variant="warning", dot=True, key="sb_badge")

        if user.can("byok:use"):
            with st.expander("BYOK API Key (Gemini / Groq / OpenRouter)", expanded=not bool(byok)):
                prov_list = list(SUPPORTED_BYOK_PROVIDERS)
                cur_prov = st.session_state.get("byok_provider", "gemini")
                if cur_prov not in prov_list:
                    cur_prov = "gemini"
                sel_provider = st.selectbox(
                    "LLM Provider",
                    options=prov_list,
                    index=prov_list.index(cur_prov),
                    key="sb_byok_provider",
                )
                sel_model = st.text_input(
                    "Model (optional)",
                    value=st.session_state.get("byok_model", ""),
                    placeholder=DEFAULT_PROVIDER_MODELS[sel_provider],
                    key="sb_byok_model",
                )
                key_input = st.text_input(
                    f"{sel_provider.title()} API Key",
                    value=st.session_state.get("byok_gemini_key", ""),
                    type="password",
                    placeholder=f"Paste your {sel_provider} key...",
                    key="sb_byok_input",
                )
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Verify & Use", key="sb_byok_save", use_container_width=True):
                        activate_byok_key(key_input, provider=sel_provider, model=sel_model)
                        st.rerun()
                with c2:
                    if st.button("Clear", key="sb_byok_clear", use_container_width=True, disabled=not bool(byok)):
                        clear_byok_key()
                        st.rerun()
                if st.session_state.get("byok_error"):
                    st.error(st.session_state["byok_error"])
                elif st.session_state.get("byok_verified_detail"):
                    st.caption(st.session_state["byok_verified_detail"])
        else:
            st.caption("BYOK requires `analyst` or `admin` role.")

        st.caption(
            f"**Index:** {status['total_chunks']} chunks ({status['compression_ratio']}x)  \n"
            f"**Window:** `{status['strategy']}` · {len(status['services'])} services  \n"
            f"**Vectors:** `{status['embedding_provider']}` ({status['embedding_dim']}d)"
        )

        with st.expander("Agent Tuning", expanded=False):
            stx.number_input(
                "Max Agent Loops",
                value=st.session_state["rca_max_iters"],
                key="sb_max_iters",
                min_value=1,
                max_value=5,
                on_change=_cb_max_iters,
            )
            stx.number_input(
                "Top-K / Window",
                value=st.session_state["rca_top_k"],
                key="sb_top_k",
                min_value=2,
                max_value=20,
                on_change=_cb_top_k,
            )
            if user.can("stream:rebuild"):
                stx.button(
                    "Reset Demo Stream",
                    key="sb_btn_reset",
                    icon="refresh-cw",
                    on_click=_cb_reset_stream,
                )

    return status
