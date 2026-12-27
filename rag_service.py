"""
rag_service.py
==============
Thread-safe singleton service shared between the Streamlit UI (`app.py`),
CLI (`main.py`), and FastAPI routes (`api_docs.py` / `api.py` / `asgi_app.py`).
"""

from __future__ import annotations

import threading
import time
from typing import Any, List, Optional

from config import Settings, get_settings
from embedding_store import HybridLogIndex
from log_stream import DEPLOY_EVENT_INDEX, get_stream, parse_log_lines, simulate_stream
from rca_agent import run_rca
from retriever import hybrid_retrieve_with_scores
from stream_processor import LogChunk, compute_window_metrics, process_stream


class RAGService:
    """Owns the live HybridLogIndex, stream metadata, and RCA execution."""

    def __init__(self, settings: Optional[Settings] = None, auto_bootstrap: bool = True):
        self._lock = threading.RLock()
        self.settings = settings or get_settings()
        self.index = HybridLogIndex(settings=self.settings)
        self.raw_events_count: int = 0
        self.strategy: str = "tumbling"
        self.bucket_seconds: int = self.settings.default_bucket_seconds
        self.split_time: Optional[str] = None
        self.source_mode: str = "kafka" if self.settings.kafka_bootstrap else "simulated"
        if auto_bootstrap:
            self.rebuild_simulated_stream(
                n_events=self.settings.default_stream_events,
                strategy="tumbling",
                bucket_seconds=self.bucket_seconds,
                seed=42,
            )

    def reload_settings(self) -> None:
        with self._lock:
            self.settings = get_settings()

    def rebuild_simulated_stream(
        self,
        n_events: int = 1000,
        strategy: str = "tumbling",
        bucket_seconds: int = 10,
        seed: Optional[int] = 42,
        use_kafka_if_configured: bool = False,
    ) -> dict[str, Any]:
        """(Re)pull events, window into semantic chunks, and build hybrid index."""
        with self._lock:
            self.reload_settings()
            if use_kafka_if_configured and self.settings.kafka_bootstrap:
                events = list(get_stream(n_events=n_events, topic=self.settings.kafka_topic))
                self.source_mode = "kafka"
            else:
                events = list(simulate_stream(n_events=n_events, seed=seed))
                self.source_mode = "simulated"

            split_idx = DEPLOY_EVENT_INDEX if len(events) > DEPLOY_EVENT_INDEX else max(1, len(events) // 2)
            split_ts = events[split_idx].timestamp if events else None

            chunks = process_stream(events, strategy=strategy, bucket_seconds=bucket_seconds)
            new_index = HybridLogIndex(settings=self.settings)
            new_index.add_chunks(chunks)

            self.index = new_index
            self.raw_events_count = len(events)
            self.strategy = strategy
            self.bucket_seconds = bucket_seconds
            self.split_time = split_ts
            return self.status()

    def ingest_logs(
        self,
        raw_text: str,
        default_service: str = "custom-service",
        default_version: str = "v1.0.0",
        strategy: Optional[str] = None,
        bucket_seconds: Optional[int] = None,
    ) -> dict[str, Any]:
        """Parse and incrementally add custom JSONL/JSON/plain logs to the active index."""
        events = parse_log_lines(
            raw_text,
            default_service=default_service,
            default_version=default_version,
        )
        if not events:
            return {"ingested_events": 0, "added_chunks": 0, "status": self.status()}

        with self._lock:
            strat = strategy or self.strategy
            bucket = bucket_seconds or self.bucket_seconds
            chunks = process_stream(events, strategy=strat, bucket_seconds=bucket)
            added = self.index.add_chunks(chunks)
            self.raw_events_count += len(events)
            transitions = self.index.deploy_transitions()
            if transitions:
                self.split_time = transitions[-1]["split_time"]
            return {
                "ingested_events": len(events),
                "candidate_chunks": len(chunks),
                "added_chunks": added,
                "status": self.status(),
            }

    def list_chunks(
        self,
        service: Optional[str] = None,
        deploy_version: Optional[str] = None,
        errors_only: bool = False,
        include_events: bool = False,
        limit: int = 100,
    ) -> List[dict[str, Any]]:
        with self._lock:
            matched: List[LogChunk] = []
            for chunk in self.index.chunks:
                if service and chunk.service != service:
                    continue
                if deploy_version and chunk.deploy_version != deploy_version:
                    continue
                if errors_only and chunk.error_count == 0:
                    continue
                matched.append(chunk)
            matched.sort(key=lambda c: c.start_time, reverse=True)
            return [c.to_dict(include_events=include_events) for c in matched[:limit]]

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        service: Optional[str] = None,
        since: Optional[str] = None,
        until: Optional[str] = None,
        deploy_version: Optional[str] = None,
    ) -> List[dict[str, Any]]:
        with self._lock:
            hits = hybrid_retrieve_with_scores(
                self.index,
                query=query,
                top_k=top_k,
                since=since,
                until=until,
                service=service,
                deploy_version=deploy_version,
            )
            return [hit.to_dict() for hit in hits]

    def investigate(
        self,
        question: str,
        split_time: Optional[str] = None,
        max_iterations: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            target_split = split_time if split_time is not None else self.split_time
            result = run_rca(
                self.index,
                question=question,
                split_time=target_split,
                max_iterations=max_iterations,
                top_k=top_k,
                settings=self.settings,
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "question": question,
            "answer": result.get("answer", ""),
            "intent": {
                "service": result.get("service"),
                "symptom": result.get("symptom"),
                "search_query": result.get("search_query"),
                "strategy": result.get("strategy"),
                "split_time": result.get("split_time"),
            },
            "correlation": result.get("correlation", {}),
            "agent_steps": result.get("agent_steps", []),
            "iterations_executed": len(result.get("completed_actions", [])),
            "completed_actions": result.get("completed_actions", []),
            "baseline_chunks": [c.to_dict(include_events=True) for c in result.get("baseline_chunks", [])],
            "recent_chunks": [c.to_dict(include_events=True) for c in result.get("recent_chunks", [])],
            "drilldown_chunks": [c.to_dict(include_events=True) for c in result.get("drilldown_chunks", [])],
            "baseline_scored": result.get("baseline_scored", []),
            "recent_scored": result.get("recent_scored", []),
            "llm_provider": result.get("llm_provider", "stub"),
            "llm_model": result.get("llm_model", "deterministic-offline"),
            "embedding_provider": self.index.embedding_provider,
            "degraded_reason": result.get("degraded_reason") or self.index.degraded_reason,
            "elapsed_ms": elapsed_ms,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            idx_summary = self.index.summary()
            global_metrics = compute_window_metrics(
                self.index.chunks,
                service=None,
                split_time=self.split_time,
            )
            chunk_count = idx_summary["total_chunks"]
            compression = round(self.raw_events_count / chunk_count, 2) if chunk_count else 0.0
            return {
                "status": "ok",
                "source_mode": self.source_mode,
                "strategy": self.strategy,
                "bucket_seconds": self.bucket_seconds,
                "raw_events_count": self.raw_events_count,
                "compression_ratio": compression,
                "split_time": self.split_time,
                "gemini_configured": self.settings.has_gemini_key,
                "llm_provider": self.settings.resolved_llm_provider,
                "llm_model": self.settings.gemini_model if self.settings.has_gemini_key else "deterministic-offline",
                "embedding_model": self.settings.gemini_embedding_model if self.settings.has_gemini_key else "hashing",
                "global_metrics": global_metrics,
                **idx_summary,
            }


_SERVICE_LOCK = threading.Lock()
_SERVICE_INSTANCE: Optional[RAGService] = None


def get_rag_service() -> RAGService:
    """Return the process-wide RAGService singleton."""
    global _SERVICE_INSTANCE
    if _SERVICE_INSTANCE is None:
        with _SERVICE_LOCK:
            if _SERVICE_INSTANCE is None:
                _SERVICE_INSTANCE = RAGService()
    return _SERVICE_INSTANCE


def reset_rag_service(service: Optional[RAGService] = None) -> RAGService:
    """Replace the singleton (useful for isolated tests)."""
    global _SERVICE_INSTANCE
    with _SERVICE_LOCK:
        _SERVICE_INSTANCE = service or RAGService()
        return _SERVICE_INSTANCE
