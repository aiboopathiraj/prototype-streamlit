"""Shared Streamlit + streamlit-stx session state, theme setup, and sidebar chrome."""

from __future__ import annotations

import inspect
from datetime import datetime
from typing import Any, Optional

import streamlit as st
import stx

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
        '[\n'
        '  {"timestamp":"2027-01-28T10:05:00+00:00","service":"auth-service","level":"WARN","trace_id":"tr-902","message":"JWKS key cache refresh took 890ms","deploy_version":"v2.4.1"},\n'
        '  {"timestamp":"2027-01-28T10:05:03+00:00","service":"auth-service","level":"ERROR","trace_id":"tr-902","message":"TokenSignatureException validating session token","deploy_version":"v2.4.1"}\n'
        ']'
    ),
    "text": (
        "[2027-01-28T10:10:00+00:00] WARN order-service: Retrying inventory reserve call\n"
        "[2027-01-28T10:10:04+00:00] ERROR inventory-service: DB connection pool exhausted (active=50, max=50)"
    ),
}

DEFAULTS: dict[str, Any] = {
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


def run_investigation(question: str) -> None:
    """Execute the LangGraph Agentic RCA loop and store structured results."""
    svc = get_rag_service()
    res = svc.investigate(
        question=question.strip() or DEFAULTS["rca_question"],
        max_iterations=int(st.session_state["rca_max_iters"]),
        top_k=int(st.session_state["rca_top_k"]),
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
    svc = get_rag_service()
    info = svc.rebuild_simulated_stream(
        n_events=int(st.session_state["rca_n_events"]),
        strategy=str(st.session_state["rca_strategy"]),
        bucket_seconds=int(st.session_state["rca_bucket_seconds"]),
        seed=42,
    )
    st.session_state["rca_result"] = None
    st.session_state["rca_selected_chunk"] = None
    st.session_state["rca_search_results"] = None
    flash_message(f"Rebuilt {info['total_chunks']} chunks from {info['raw_events_count']} events")


def render_sidebar() -> dict[str, Any]:
    """Render shared expandable sidebar chrome across all multipage views."""
    ensure_defaults()
    svc = get_rag_service()
    status = svc.status()

    with st.sidebar:
        st.caption("AGENTIC LOG RCA · SUPABASE DARK")
        if status["gemini_configured"] and not status.get("degraded_reason"):
            stx.badge(f"Gemini: {status['llm_model']}", variant="success", dot=True, key="sb_badge")
        else:
            stx.badge("Offline Demo Mode", variant="warning", dot=True, key="sb_badge")

        st.divider()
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
            stx.button(
                "Reset Demo Stream",
                key="sb_btn_reset",
                icon="refresh-cw",
                on_click=_cb_reset_stream,
            )

    return status
