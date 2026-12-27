"""Tests for iterative LangGraph Agentic RAG and Gemini integration mocks."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from config import get_settings
from embedding_store import HybridLogIndex
from log_stream import DEPLOY_EVENT_INDEX, LogEvent, simulate_stream
from rca_agent import _GeminiLLM, run_rca
from stream_processor import process_stream


def _build_offline_index(monkeypatch, n_events: int = 1000):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    settings = get_settings()
    events = list(simulate_stream(n_events=n_events, seed=42))
    split_time = events[DEPLOY_EVENT_INDEX].timestamp if n_events > DEPLOY_EVENT_INDEX else None
    chunks = process_stream(events, strategy="tumbling", bucket_seconds=10)
    idx = HybridLogIndex(settings=settings)
    idx.add_chunks(chunks)
    return idx, split_time, settings


def test_offline_agentic_loop_follows_clues_and_auto_detects_split(monkeypatch):
    idx, _split_time, settings = _build_offline_index(monkeypatch)
    result = run_rca(
        idx,
        question="Why are payment failures increasing after the latest deployment?",
        split_time=None,  # verify agent detects deploy transition automatically
        max_iterations=3,
        settings=settings,
    )

    assert result["service"] == "payment-service"
    assert result["split_time"] is not None
    assert "initial_split" in result["completed_actions"]
    assert "follow_error_clues" in result["completed_actions"]
    assert result["correlation"]["deploy_version_changed"] is True
    assert result["correlation"]["recent_error_rate"] > result["correlation"]["baseline_error_rate"]
    assert "payment-service" in result["answer"]
    assert any(s["node"] == "evaluate_evidence" for s in result["agent_steps"])


def test_agent_broadens_scope_when_target_service_has_no_errors(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = get_settings()

    t0 = datetime(2026, 12, 27, 10, 0, 0, tzinfo=timezone.utc)
    events = [
        LogEvent(t0.replace(second=1).isoformat(), "auth-service", "INFO", "t1", "User logged in", "v1.0.0"),
        LogEvent(t0.replace(second=20).isoformat(), "auth-service", "INFO", "t2", "User logged in", "v1.1.0"),
        LogEvent(
            t0.replace(second=25).isoformat(),
            "inventory-service",
            "ERROR",
            "t3",
            "DB connection pool exhausted (active=50, max=50)",
            "v1.1.0",
        ),
    ]
    chunks = process_stream(events, strategy="tumbling", bucket_seconds=10)
    idx = HybridLogIndex(settings=settings)
    idx.add_chunks(chunks)

    # Question asks about auth-service, but actual errors happened in inventory-service
    result = run_rca(idx, question="Are failures happening in auth-service?", max_iterations=3, settings=settings)

    assert "broaden_scope" in result["completed_actions"]
    assert any(c.service == "inventory-service" for c in result["recent_chunks"])
    assert result["correlation"]["scope_service"] == "all-services"


def test_gemini_llm_reflection_loop_with_mocked_client(monkeypatch):
    idx, split_time, _ = _build_offline_index(monkeypatch)

    monkeypatch.setenv("GEMINI_API_KEY", "fake-free-tier-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    settings = get_settings()

    responses = iter(
        [
            json.dumps(
                {
                    "service": "payment-service",
                    "symptom": "payment failures",
                    "search_query": "payment error",
                    "strategy": "comparative_deploy",
                }
            ),
            json.dumps(
                {
                    "sufficient": False,
                    "next_action": "follow_error_clues",
                    "refined_query": "card-processor DB connection pool",
                    "reason": "Need downstream trace and clue context.",
                }
            ),
            json.dumps(
                {
                    "sufficient": True,
                    "next_action": "synthesize",
                    "refined_query": None,
                    "reason": "Clues and telemetry confirm root cause.",
                }
            ),
            "Root cause confirmed: post-v2.4.0 payment-service error spike caused by card-processor circuit breaker and pool exhaustion.",
        ]
    )

    monkeypatch.setattr(
        _GeminiLLM,
        "generate_text",
        lambda self, prompt, system="", json_mode=False: next(responses),
    )
    monkeypatch.setattr(_GeminiLLM, "is_live", property(lambda self: True))

    result = run_rca(
        idx,
        question="Why are payment failures spiking?",
        split_time=split_time,
        max_iterations=3,
        settings=settings,
    )

    assert result["llm_provider"] == "gemini"
    assert result["completed_actions"] == ["initial_split", "follow_error_clues"]
    assert "Root cause confirmed" in result["answer"]
