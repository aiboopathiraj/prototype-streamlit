"""Page 1: RCA Assistant — ask questions, trigger prompt chips, inspect reasoning & citations."""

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
    PROMPT_PRESETS,
    active_byok_config,
    current_user,
    ensure_defaults,
    format_short_dt,
    inspect_chunk_from_row,
    render_flash_toast,
    run_investigation,
    truncate_text,
)


def _cb_question(value: str) -> None:
    st.session_state["rca_question"] = value


def _cb_prompt(value: str) -> None:
    st.session_state["rca_question"] = value
    run_investigation(value)


def _cb_run_btn(_value: bool = True) -> None:
    run_investigation(str(st.session_state["rca_question"]))


def render_page() -> None:
    ensure_defaults()
    render_flash_toast()
    user = current_user()
    if user is None:
        st.warning("Sign in required.")
        return

    byok_key, byok_prov, byok_model = active_byok_config()
    status = get_rag_service().status(api_key=byok_key, provider=byok_prov, model=byok_model)
    metrics = status.get("global_metrics", {})

    st.title("Agentic Log RCA Assistant")
    st.caption(
        "Pick a one-click incident prompt or ask your own question. "
        "The LangGraph agent compares pre- and post-deploy windows and cites matching log chunks."
    )

    if status["byok_active"] and status["llm_configured"]:
        stx.alert(
            f"BYOK {status['llm_provider'].upper()} Active ({status['llm_model']})",
            description=(
                f"LangGraph agent running live on your verified {status['llm_provider']} key "
                f"(embeddings: {status['embedding_provider']})."
            ),
            variant="info",
            key="inv_env_alert",
        )
    elif status["llm_configured"]:
        stx.alert(
            f"Server {status['llm_provider'].upper()} Active ({status['llm_model']})",
            description=(
                f"LangGraph agent running on server {status['llm_provider']} key "
                f"(embeddings: {status['embedding_provider']})."
            ),
            variant="info",
            key="inv_env_alert",
        )
    else:
        stx.alert(
            "Running in Offline Demo Mode",
            description=(
                status.get("degraded_reason")
                or "Add a Gemini, Groq, or OpenRouter API key in the sidebar (BYOK API Key) or configure server Secrets."
            ),
            variant="info",
            key="inv_env_alert",
        )

    b_rate = round(metrics.get("baseline_error_rate", 0.0) * 100, 1)
    r_rate = round(metrics.get("recent_error_rate", 0.0) * 100, 1)
    delta_pp = round(r_rate - b_rate, 1)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        stx.metric_card(
            "Raw Log Events",
            f"{status['raw_events_count']:,}",
            description=f"Source: {status['source_mode']}",
            key="inv_m_events",
        )
    with m2:
        stx.metric_card(
            "Semantic Chunks",
            str(status["total_chunks"]),
            description=f"{status['compression_ratio']}x ({status['strategy']})",
            key="inv_m_chunks",
        )
    with m3:
        stx.metric_card(
            "Post-Deploy Error Rate",
            f"{r_rate}%",
            delta=delta_pp,
            delta_suffix="pp",
            description=f"Baseline: {b_rate}%",
            key="inv_m_err",
        )
    with m4:
        versions = " -> ".join(status["deploy_versions"]) if status["deploy_versions"] else "—"
        stx.metric_card(
            "Deploy Versions",
            versions,
            description=f"{len(status['services'])} services",
            key="inv_m_ver",
        )

    stx.separator(label="Ask the Agent", key="inv_sep_ask")
    if not user.can("rag:investigate"):
        stx.alert(
            "Read-Only Role (`viewer`)",
            description="Your role allows browsing logs and running search on Log Explorer, but Agentic RCA requires `analyst` or `admin`.",
            variant="info",
            key="inv_rbac_alert",
        )
        return

    stx.prompt_chips(
        PROMPT_PRESETS,
        label="Try a common incident question",
        key="inv_chips",
        on_select=_cb_prompt,
    )

    q_col, btn_col = st.columns([5, 1])
    with q_col:
        stx.input(
            "Incident question",
            value=st.session_state["rca_question"],
            key="inv_question_input",
            on_change=_cb_question,
        )
    with btn_col:
        st.write("")
        st.write("")
        stx.button("Run RCA", key="inv_btn_run", icon="sparkles", on_click=_cb_run_btn)

    res = st.session_state.get("rca_result")
    if res is None:
        stx.empty_state(
            "Ready to investigate",
            description="Click any quick prompt above or press Run RCA to launch the LangGraph reflection loop.",
            icon="search",
            action_label="Investigate Latest Deployment",
            on_action=_cb_run_btn,
            key="inv_empty",
        )
        return

    corr = res.get("correlation", {})
    intent = res.get("intent", {})

    left, right = st.columns([2, 1])
    with left:
        stx.card(
            "Root-Cause Explanation",
            subtitle=f"Question: {res['question']}",
            body=res["answer"],
            items=[
                {"label": "Service Scope", "value": intent.get("service") or "all-services"},
                {"label": "Agent Loops", "value": res["iterations_executed"]},
                {"label": "LLM", "value": f"{res['llm_model']} ({res.get('key_source', 'none')})"},
                {"label": "Split Time", "value": format_short_dt(intent.get("split_time"))},
            ],
            footer=f"Completed in {res['elapsed_ms']}ms | Actions: {', '.join(res.get('completed_actions', []))}",
            badge="BYOK Active" if res.get("byok_active") else ("Deploy Shift Detected" if corr.get("deploy_version_changed") else "Analyzed"),
            badge_variant="success",
            icon="activity",
            key="inv_card_answer",
        )
    with right:
        stx.bento_card(
            "Window Error Delta",
            description=f"{corr.get('baseline_error_rate', 0):.1%} -> {corr.get('recent_error_rate', 0):.1%}",
            value=f"{corr.get('error_rate_delta', 0):+.1%}",
            tag="Full Window",
            accent="destructive" if corr.get("error_rate_delta", 0) > 0.05 else "success",
            key="inv_bento_delta",
        )
        stx.json_viewer(
            {
                "intent": intent,
                "top_recent_errors": corr.get("top_recent_errors", []),
            },
            title="Plan & Top Error Signatures",
            key="inv_json_summary",
        )

    steps_lines = [
        f"[Iter {s['iteration']}] {s['node']} -> {s['action']} ({s['elapsed_ms']}ms)\n  {s['detail']}"
        for s in res.get("agent_steps", [])
    ]
    stx.thinking_block(
        "\n".join(steps_lines),
        title="Agent Reasoning Steps (LangGraph Reflection Trace)",
        elapsed_seconds=max(1, round(res["elapsed_ms"] / 1000)),
        status="done",
        default_open=False,
        key="inv_thinking",
    )

    evidence_rows = []
    for label, bucket in (
        ("baseline", res.get("baseline_chunks", [])),
        ("recent", res.get("recent_chunks", [])),
        ("drilldown", res.get("drilldown_chunks", [])),
    ):
        for row in bucket:
            evidence_rows.append(
                {
                    "window": label,
                    "chunk_id": row["chunk_id"],
                    "service": row["service"],
                    "deploy_version": row["deploy_version"],
                    "start_time": format_short_dt(row["start_time"]),
                    "errors": row["error_count"],
                    "preview": truncate_text(row["preview"], 56),
                }
            )

    stx.data_grid(
        evidence_rows,
        [
            {"key": "window", "label": "Window"},
            {"key": "service", "label": "Service"},
            {"key": "deploy_version", "label": "Ver"},
            {"key": "start_time", "label": "Start Time"},
            {"key": "errors", "label": "Errors", "format": "number", "align": "right"},
            {"key": "preview", "label": "Sample Line"},
        ],
        title="Cited Log Chunks (click any row to inspect raw logs)",
        page_size=6,
        filterable=True,
        selectable=False,
        key="inv_grid_evidence",
        on_row_click=inspect_chunk_from_row,
    )

    if st.session_state.get("rca_selected_chunk"):
        stx.json_viewer(
            st.session_state["rca_selected_chunk"],
            title=f"Chunk Inspector: {st.session_state['rca_selected_chunk']['chunk_id']}",
            key="inv_chunk_inspector",
        )


render_page()
