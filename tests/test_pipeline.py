"""Unit tests for config, stream simulation, window splitting, hybrid retrieval, and metrics."""

from __future__ import annotations

from datetime import datetime, timezone

from config import get_settings
from embedding_store import HybridLogIndex, IncrementalBM25, _GeminiEmbedder, tokenize_log_text
from log_stream import DEPLOY_EVENT_INDEX, LogEvent, parse_log_lines, simulate_stream
from retriever import hybrid_retrieve, hybrid_retrieve_with_scores, retrieve_related_traces
from stream_processor import compute_window_metrics, detect_deploy_transitions, process_stream


def test_settings_loads_env_overrides(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("MAX_AGENT_ITERATIONS", "4")
    settings = get_settings()
    assert settings.has_gemini_key is True
    assert settings.resolved_llm_provider == "gemini"
    assert settings.resolved_embedding_provider == "gemini"
    assert settings.gemini_model == "gemini-2.5-flash-lite"
    assert settings.max_agent_iterations == 4


def test_tumbling_windows_never_mix_deploy_versions():
    events = list(simulate_stream(n_events=1000, seed=42))
    split_time = events[DEPLOY_EVENT_INDEX].timestamp
    chunks = process_stream(events, strategy="tumbling", bucket_seconds=10)

    assert len(chunks) > 0
    for chunk in chunks:
        versions = {e.deploy_version for e in chunk.events}
        assert len(versions) == 1, f"Chunk {chunk.chunk_id} mixed versions: {versions}"

    transitions = detect_deploy_transitions(chunks)
    assert len(transitions) == 1
    assert transitions[0]["from_version"] == "v2.3.1"
    assert transitions[0]["to_version"] == "v2.4.0"
    assert transitions[0]["split_time"] == split_time


def test_session_window_correlates_multi_service_traces():
    events = list(simulate_stream(n_events=200, seed=42))
    chunks = process_stream(events, strategy="session")
    multi_event_chunks = [c for c in chunks if len(c.events) > 1]
    assert len(multi_event_chunks) > 0
    assert any(len({e.service for e in c.events}) > 1 for c in multi_event_chunks)


def test_prefiltered_hybrid_retrieve_does_not_starve_smaller_service(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    settings = get_settings()

    # Create 40 error chunks in payment-service and 2 rare chunks in auth-service
    now = datetime(2026, 12, 27, 10, 0, 0, tzinfo=timezone.utc)
    events = []
    for i in range(40):
        events.append(
            LogEvent(
                timestamp=now.replace(second=i % 50, minute=i // 50).isoformat(),
                service="payment-service",
                level="ERROR",
                trace_id=f"pay-{i}",
                message="timeout failure error payment gateway",
                deploy_version="v2.4.0",
            )
        )
    for i in range(2):
        events.append(
            LogEvent(
                timestamp=now.replace(second=i).isoformat(),
                service="auth-service",
                level="ERROR",
                trace_id=f"auth-{i}",
                message="timeout failure error token signature expired",
                deploy_version="v2.4.0",
            )
        )

    chunks = process_stream(events, strategy="session")
    index = HybridLogIndex(settings=settings)
    index.add_chunks(chunks)

    # Pre-filtering must find auth-service even when payment-service dominates top-k=24
    hits = hybrid_retrieve(index, "timeout failure error", top_k=5, service="auth-service")
    assert len(hits) == 2
    assert all(c.service == "auth-service" for c in hits)


def test_incremental_bm25_and_nonzero_filtering():
    bm25 = IncrementalBM25()
    bm25.add_documents(["NullPointerException in PaymentValidator.validate()"])
    bm25.add_documents(["Healthy request processed successfully"])
    # Incrementally append a third document
    bm25.add_documents(["Circuit breaker OPEN for card-processor"])

    hits = bm25.search("PaymentValidator", top_k=5)
    assert len(hits) == 1
    assert hits[0][0] == 0
    assert hits[0][1] > 0.0

    # Tokens with sub-splits work cleanly
    tokens = tokenize_log_text("PaymentValidator.validate() card-processor")
    assert "paymentvalidator" in tokens
    assert "validate" in tokens
    assert "card-processor" in tokens


def test_compute_window_metrics_is_unbiased_across_all_chunks():
    events = list(simulate_stream(n_events=1000, seed=42))
    split_time = events[DEPLOY_EVENT_INDEX].timestamp
    chunks = process_stream(events, strategy="tumbling", bucket_seconds=10)
    metrics = compute_window_metrics(chunks, service="payment-service", split_time=split_time)

    assert metrics["baseline_deploy_versions"] == ["v2.3.1"]
    assert metrics["recent_deploy_versions"] == ["v2.4.0"]
    assert metrics["deploy_version_changed"] is True
    assert metrics["recent_error_rate"] > metrics["baseline_error_rate"]
    assert metrics["error_rate_delta"] > 0.15


def test_parse_log_lines_and_trace_expansion(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    raw = (
        '[28/01/2027T10:00:00] WARN order-service: Slow payment call\n'
        '{"timestamp":"2026-12-27T11:00:01+00:00","service":"payment-service","level":"ERROR","trace_id":"t-99","message":"Card timeout","deploy_version":"v2.5.0"}\n'
    )
    parsed = parse_log_lines(raw)
    assert len(parsed) == 2
    assert parsed[0].service == "order-service"
    assert parsed[0].timestamp.startswith("2027-01-28T10:00:00")
    assert parsed[1].level == "ERROR"

    events = list(simulate_stream(n_events=120, seed=42))
    chunks = process_stream(events, strategy="tumbling", bucket_seconds=10)
    index = HybridLogIndex(settings=get_settings())
    index.add_chunks(chunks)

    scored = hybrid_retrieve_with_scores(index, "payment failure timeout", top_k=3, service="payment-service")
    assert len(scored) > 0
    related = retrieve_related_traces(index, [s.chunk for s in scored], limit=4)
    assert all(c.chunk_id not in {s.chunk.chunk_id for s in scored} for c in related)


def test_gemini_embedder_batches_normalizes_and_caches(monkeypatch):
    class _FakeEmb:
        def __init__(self, values):
            self.values = values

    class _FakeResp:
        def __init__(self, count):
            self.embeddings = [_FakeEmb([3.0, 4.0, 0.0, 0.0]) for _ in range(count)]

    call_sizes = []

    class _FakeModels:
        def embed_content(self, model, contents, config):
            call_sizes.append(len(contents))
            return _FakeResp(len(contents))

    class _FakeClient:
        def __init__(self, api_key):
            self.models = _FakeModels()

    import google.genai as genai

    monkeypatch.setattr(genai, "Client", _FakeClient)
    embedder = _GeminiEmbedder(api_key="fake-key", dim=4, batch_size=2)
    vecs = embedder.encode(["a", "b", "c"])
    assert vecs.shape == (3, 4)
    assert call_sizes == [2, 1]
    assert abs(float(vecs[0][0]) - 0.6) < 1e-5

    # Single query should hit LRU cache on repeated call
    embedder.encode(["single query"])
    embedder.encode(["single query"])
    assert call_sizes == [2, 1, 1]


def test_chunk_embedding_text_is_compact_to_stay_under_free_tier_tpm():
    events = list(simulate_stream(n_events=1000, seed=42))
    chunks = process_stream(events, strategy="tumbling", bucket_seconds=10)
    total_embed_chars = sum(len(c.as_embedding_text()) for c in chunks)
    total_full_chars = sum(len(c.as_text()) for c in chunks)
    assert total_embed_chars < total_full_chars * 0.3
    assert all(len(c.as_embedding_text()) <= 720 for c in chunks)

