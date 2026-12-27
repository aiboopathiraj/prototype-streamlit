"""Page 2: Log Stream & Explorer — hybrid search, custom log ingestion, and RBAC-gated stream tuning."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
import stx

from auth import get_auth_manager
from rag_service import get_rag_service
from ui_shared import (
    SAMPLE_LOGS,
    active_byok_config,
    current_user,
    ensure_defaults,
    flash_message,
    format_short_dt,
    inspect_chunk_from_row,
    render_flash_toast,
    truncate_text,
)

INGEST_SAMPLES = [
    {
        "label": "JSONL Sample",
        "value": "jsonl",
        "description": "One JSON log object per line",
    },
    {
        "label": "JSON Array Sample",
        "value": "json_array",
        "description": "Standard JSON [...] batch",
    },
    {
        "label": "Plain Text Sample",
        "value": "text",
        "description": "[timestamp] LEVEL service: message",
    },
]


def _cb_logs_tab(value: str) -> None:
    st.session_state["logs_active_tab"] = value


def _cb_search_query(value: str) -> None:
    st.session_state["rca_search_query"] = value


def _cb_search_service() -> None:
    st.session_state["rca_search_service"] = st.session_state.get("logs_search_svc_st", "all")


def _cb_run_search(_value: bool = True) -> None:
    user = current_user()
    if not user or not user.can("rag:search"):
        flash_message("Permission denied.")
        return
    svc = get_rag_service()
    service_filter = st.session_state.get("logs_search_svc_st") or st.session_state["rca_search_service"]
    st.session_state["rca_search_service"] = service_filter
    byok_key, byok_prov, byok_model = active_byok_config()
    hits = svc.retrieve(
        query=str(st.session_state["rca_search_query"]).strip() or "error",
        top_k=int(st.session_state["rca_top_k"]),
        service=None if service_filter == "all" else service_filter,
        api_key=byok_key,
        provider=byok_prov,
        model=byok_model,
    )
    st.session_state["rca_search_results"] = hits
    flash_message(f"Hybrid search returned {len(hits)} chunks")


def _cb_sample_select(sample_key: str) -> None:
    if sample_key in SAMPLE_LOGS:
        st.session_state["rca_custom_logs"] = SAMPLE_LOGS[sample_key]
        st.session_state["rca_ingest_error"] = None
        flash_message(f"Loaded {sample_key.replace('_', ' ')} template")


def _cb_custom_logs(value: str) -> None:
    st.session_state["rca_custom_logs"] = value


def _cb_custom_service(value: str) -> None:
    st.session_state["rca_custom_service"] = value


def _cb_custom_version(value: str) -> None:
    st.session_state["rca_custom_version"] = value


def _ingest_text(raw_text: str) -> None:
    user = current_user()
    if not user or not user.can("logs:ingest"):
        st.session_state["rca_ingest_error"] = "Permission denied: requires `analyst` or `admin` role."
        return

    svc = get_rag_service()
    st.session_state["rca_ingest_error"] = None
    if not raw_text.strip():
        st.session_state["rca_ingest_error"] = "Please paste log lines or upload a log file first."
        return
    try:
        byok_key, byok_prov, byok_model = active_byok_config()
        out = svc.ingest_logs(
            raw_text=raw_text,
            default_service=str(st.session_state["rca_custom_service"] or "custom-service"),
            default_version=str(st.session_state["rca_custom_version"] or "v1.0.0"),
            strategy=str(st.session_state["rca_strategy"]),
            bucket_seconds=int(st.session_state["rca_bucket_seconds"]),
            api_key=byok_key,
            provider=byok_prov,
            model=byok_model,
        )
    except Exception as exc:
        st.session_state["rca_ingest_error"] = f"Could not parse logs: {exc}"
        return

    get_auth_manager().log_audit(user.username, "logs:ingest", f"events={out['ingested_events']}")
    st.session_state["rca_ingest_report"] = {
        "ingested_events": out["ingested_events"],
        "candidate_chunks": out.get("candidate_chunks", 0),
        "added_chunks": out["added_chunks"],
        "total_chunks": out["status"]["total_chunks"],
        "services": out["status"]["services"],
    }
    flash_message(f"Ingested {out['ingested_events']} events (+{out['added_chunks']} chunks)")


def _cb_ingest_logs(_value: bool = True) -> None:
    _ingest_text(str(st.session_state["rca_custom_logs"]))


def _cb_strategy(value: str) -> None:
    st.session_state["rca_strategy"] = value


def _cb_n_events(value: float) -> None:
    st.session_state["rca_n_events"] = int(value)


def _cb_bucket(value: float) -> None:
    st.session_state["rca_bucket_seconds"] = int(value)


def _cb_rebuild_stream(_value: bool = True) -> None:
    user = current_user()
    if not user or not user.can("stream:rebuild"):
        flash_message("Admin permission required to rebuild stream.")
        return
    svc = get_rag_service()
    info = svc.rebuild_simulated_stream(
        n_events=int(st.session_state["rca_n_events"]),
        strategy=str(st.session_state["rca_strategy"]),
        bucket_seconds=int(st.session_state["rca_bucket_seconds"]),
        seed=42,
    )
    get_auth_manager().log_audit(user.username, "stream:rebuild", f"strategy={st.session_state['rca_strategy']}")
    st.session_state["rca_result"] = None
    st.session_state["rca_selected_chunk"] = None
    st.session_state["rca_search_results"] = None
    st.session_state["rca_ingest_report"] = None
    flash_message(f"Re-indexed {info['raw_events_count']} events into {info['total_chunks']} chunks")


def _format_corpus_rows(rows: list[dict]) -> list[dict]:
    return [
        {
            "chunk_id": row["chunk_id"],
            "service": row["service"],
            "deploy_version": row["deploy_version"],
            "event_count": row["event_count"],
            "error_count": row["error_count"],
            "start_time": format_short_dt(row["start_time"]),
        }
        for row in rows
    ]


def _format_search_rows(rows: list[dict]) -> list[dict]:
    return [
        {
            "chunk_id": row["chunk_id"],
            "service": row["service"],
            "deploy_version": row["deploy_version"],
            "rrf_score": row.get("rrf_score"),
            "error_count": row["error_count"],
            "start_time": format_short_dt(row["start_time"]),
            "preview": truncate_text(row.get("preview", ""), 48),
        }
        for row in rows
    ]


def render_page() -> None:
    ensure_defaults()
    st.session_state.setdefault("logs_active_tab", "explore")
    render_flash_toast()

    user = current_user()
    if user is None:
        st.warning("Sign in required.")
        return

    svc = get_rag_service()
    byok_key, byok_prov, byok_model = active_byok_config()
    status = svc.status(api_key=byok_key, provider=byok_prov, model=byok_model)

    st.title("Log Stream & Hybrid Explorer")
    st.caption(
        "Search indexed log windows with pre-filtered Vector + BM25 RRF, append custom logs, "
        "or tune tumbling/session window parameters."
    )

    stx.tabs(
        [
            {"label": "Search & Corpus", "value": "explore"},
            {"label": "Append Custom Logs", "value": "ingest"},
            {"label": "Stream & Windowing", "value": "stream"},
        ],
        value=st.session_state["logs_active_tab"],
        label="Workspace",
        key="logs_tabs",
        on_change=_cb_logs_tab,
    )

    active_tab = st.session_state["logs_active_tab"]

    if active_tab == "explore":
        s1, s2, s3 = st.columns([3, 1, 1])
        with s1:
            stx.input(
                "Hybrid search query",
                value=st.session_state["rca_search_query"],
                key="logs_search_input",
                on_change=_cb_search_query,
            )
        with s2:
            service_options = ["all", *status["services"]]
            if st.session_state.get("logs_search_svc_st") not in service_options:
                st.session_state["logs_search_svc_st"] = (
                    st.session_state["rca_search_service"]
                    if st.session_state.get("rca_search_service") in service_options
                    else "all"
                )
            selected_svc = st.selectbox(
                "Service",
                options=service_options,
                key="logs_search_svc_st",
                on_change=_cb_search_service,
            )
            st.session_state["rca_search_service"] = selected_svc
        with s3:
            st.write("")
            st.write("")
            stx.button("Search", key="logs_btn_search", icon="search", on_click=_cb_run_search)

        if st.session_state.get("rca_search_results") is not None:
            stx.data_grid(
                _format_search_rows(st.session_state["rca_search_results"]),
                [
                    {"key": "chunk_id", "label": "Chunk ID"},
                    {"key": "service", "label": "Service"},
                    {"key": "deploy_version", "label": "Ver"},
                    {"key": "rrf_score", "label": "RRF", "format": "number", "align": "right"},
                    {"key": "error_count", "label": "Errors", "format": "number", "align": "right"},
                    {"key": "start_time", "label": "Start Time"},
                ],
                title="Hybrid Search Results (click a row to inspect)",
                page_size=6,
                filterable=True,
                selectable=False,
                key="logs_grid_hits",
                on_row_click=inspect_chunk_from_row,
            )

        corpus_rows = _format_corpus_rows(svc.list_chunks(limit=120, include_events=False))
        stx.data_grid(
            corpus_rows,
            [
                {"key": "chunk_id", "label": "Chunk ID"},
                {"key": "service", "label": "Service"},
                {"key": "deploy_version", "label": "Ver"},
                {"key": "event_count", "label": "Events", "format": "number", "align": "right"},
                {"key": "error_count", "label": "Errors", "format": "number", "align": "right"},
                {"key": "start_time", "label": "Start Time"},
            ],
            title="Indexed Semantic Chunks (click any row to inspect events)",
            page_size=8,
            filterable=True,
            selectable=False,
            key="logs_grid_corpus",
            on_row_click=inspect_chunk_from_row,
        )

    elif active_tab == "ingest":
        if not user.can("logs:ingest"):
            stx.alert(
                "Permission Required (`analyst` or `admin`)",
                description=f"Your current role is `{user.role}`. Only `analyst` and `admin` roles can ingest new logs.",
                variant="info",
                key="ingest_rbac_alert",
            )
            return

        stx.prompt_chips(
            INGEST_SAMPLES,
            label="Load a ready-to-use log format sample",
            key="ingest_sample_chips",
            on_select=_cb_sample_select,
        )

        left, right = st.columns([2, 1])
        with left:
            stx.textarea(
                "Paste JSONL, JSON array, or plain-text log lines",
                value=st.session_state["rca_custom_logs"],
                key="logs_custom_textarea",
                on_change=_cb_custom_logs,
            )
            uploaded = st.file_uploader(
                "Or upload a log file (.log, .txt, .jsonl, .json)",
                type=["log", "txt", "jsonl", "json"],
                key="logs_file_uploader",
            )
            if uploaded is not None:
                file_text = uploaded.read().decode("utf-8", errors="replace")
                st.session_state["rca_custom_logs"] = file_text
                if st.button("Ingest Uploaded File", key="btn_ingest_file"):
                    _ingest_text(file_text)
        with right:
            stx.card(
                "Fallback Metadata & Formats",
                subtitle="Used when lines omit service/version",
                body=(
                    "Supports JSONL lines, JSON arrays, or `[28/01/2027T10:00:00]` / ISO-timestamped "
                    "plain text lines (`[ts] LEVEL service: message`)."
                ),
                items=[
                    {"label": "Window Mode", "value": st.session_state["rca_strategy"]},
                    {"label": "Active Chunks", "value": status["total_chunks"]},
                ],
                badge="Incremental Index",
                badge_variant="success",
                icon="upload",
                key="ingest_help_card",
            )
            stx.input(
                "Default Service (fallback)",
                value=st.session_state["rca_custom_service"],
                key="logs_custom_svc",
                on_change=_cb_custom_service,
            )
            stx.input(
                "Default Deploy Version (fallback)",
                value=st.session_state["rca_custom_version"],
                key="logs_custom_ver",
                on_change=_cb_custom_version,
            )
            stx.button(
                "Ingest Custom Logs",
                key="logs_btn_ingest",
                icon="upload",
                on_click=_cb_ingest_logs,
            )

        if st.session_state.get("rca_ingest_error"):
            stx.alert(
                "Log Ingestion Error",
                description=st.session_state["rca_ingest_error"],
                variant="info",
                key="ingest_err_alert",
            )
        elif st.session_state.get("rca_ingest_report"):
            rep = st.session_state["rca_ingest_report"]
            stx.alert(
                f"Indexed {rep['ingested_events']} events into {rep['added_chunks']} new chunk(s)",
                description=f"Corpus now holds {rep['total_chunks']} chunks across {', '.join(rep['services'])}.",
                variant="info",
                key="ingest_ok_alert",
            )

    elif active_tab == "stream":
        if not user.can("stream:rebuild"):
            stx.alert(
                "Admin Permission Required",
                description=f"Your role is `{user.role}`. Rebuilding or resetting the simulated log stream is restricted to `admin`.",
                variant="info",
                key="stream_rbac_alert",
            )
            return

        c1, c2 = st.columns(2)
        with c1:
            stx.toggle_group(
                "Window Strategy",
                ["tumbling", "session"],
                value=st.session_state["rca_strategy"],
                key="logs_strategy",
                on_change=_cb_strategy,
            )
            stx.number_input(
                "Simulated Events",
                value=st.session_state["rca_n_events"],
                key="logs_n_events",
                min_value=50,
                max_value=10000,
                on_change=_cb_n_events,
            )
        with c2:
            stx.slider(
                "Tumbling Bucket Size",
                5,
                60,
                st.session_state["rca_bucket_seconds"],
                step=5,
                unit="s",
                key="logs_bucket",
                on_change=_cb_bucket,
            )
            stx.button(
                "Rebuild Stream Index",
                key="logs_btn_rebuild",
                icon="refresh-cw",
                on_click=_cb_rebuild_stream,
            )

    if st.session_state.get("rca_selected_chunk"):
        stx.json_viewer(
            st.session_state["rca_selected_chunk"],
            title=f"Chunk Inspector: {st.session_state['rca_selected_chunk']['chunk_id']}",
            key="logs_chunk_inspector",
        )


render_page()
