"""
rag_service.py
==============
Thread-safe singleton service shared between the Streamlit UI (`app.py`),
CLI (`main.py`), and FastAPI routes (`api_docs.py` / `api.py` / `asgi_app.py`).

Supports per-user / per-request BYOK (`api_key`) so each authenticated user's
own Gemini API key powers both embeddings (`gemini-embedding-001`) and the
LangGraph reflection agent (`gemini-2.5-flash`) without vector-space mismatch.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from typing import Any, List, Optional, Tuple

from config import Settings, get_settings
from embedding_store import HybridLogIndex
from log_stream import DEPLOY_EVENT_INDEX, get_stream, parse_log_lines, simulate_stream
from rca_agent import run_rca
from retriever import hybrid_retrieve_with_scores
from stream_processor import LogChunk, compute_window_metrics, process_stream


class RAGService:
    """Owns the live HybridLogIndex, stream metadata, BYOK index cache, and RCA execution."""

    def __init__(self, settings: Optional[Settings] = None, auto_bootstrap: bool = True):
        self._lock = threading.RLock()
        self.settings = settings or get_settings()
        self.index = HybridLogIndex(settings=self.settings)
        self.raw_events_count: int = 0
        self.strategy: str = "tumbling"
        self.bucket_seconds: int = self.settings.default_bucket_seconds
        self.split_time: Optional[str] = None
        self.source_mode: str = "kafka" if self.settings.kafka_bootstrap else "simulated"
        self._revision: int = 0
        self._byok_indexes: OrderedDict[str, Tuple[int, HybridLogIndex]] = OrderedDict()
        self._byok_cache_limit = 8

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

    def _resolve_runtime(
        self,
        api_key: Optional[str] = None,
    ) -> Tuple[HybridLogIndex, Settings, str]:
        """Resolve `(index, settings, key_source)` for server key, BYOK, or offline mode."""
        cleaned = api_key.strip() if api_key else ""
        if cleaned:
            key_fp = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
            effective = self.settings.with_gemini_key(cleaned)
            cached = self._byok_indexes.get(key_fp)
            if cached is not None:
                rev, idx = cached
                if rev != self._revision:
                    if len(idx.chunks) > len(self.index.chunks) or any(
                        c.chunk_id not in idx._chunk_ids for c in self.index.chunks[:1]
                    ):
                        idx = HybridLogIndex(settings=effective)
                    idx.add_chunks(self.index.chunks)
                    self._byok_indexes[key_fp] = (self._revision, idx)
                self._byok_indexes.move_to_end(key_fp)
                return idx, effective, "byok"

            byok_idx = HybridLogIndex(settings=effective)
            byok_idx.add_chunks(self.index.chunks)
            self._byok_indexes[key_fp] = (self._revision, byok_idx)
            if len(self._byok_indexes) > self._byok_cache_limit:
                self._byok_indexes.popitem(last=False)
            return byok_idx, effective, "byok"

        # Refresh settings dynamically if server .env / st.secrets got populated
        if not self.settings.has_gemini_key:
            fresh = get_settings()
            if fresh.has_gemini_key:
                self.settings = fresh
                rebuilt = HybridLogIndex(settings=self.settings)
                rebuilt.add_chunks(self.index.chunks)
                self.index = rebuilt

        source = "server" if self.settings.has_gemini_key else "none"
        return self.index, self.settings, source

    def rebuild_simulated_stream(
        self,
        n_events: int = 1000,
        strategy: str = "tumbling",
        bucket_seconds: int = 10,
        seed: Optional[int] = 42,
        use_kafka_if_configured: bool = False,
    ) -> dict[str, Any]:
        """(Re)pull events, window into semantic chunks, and rebuild the hybrid index."""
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
            self._revision += 1
            self._byok_indexes.clear()
            return self.status()

    def ingest_logs(
        self,
        raw_text: str,
        default_service: str = "custom-service",
        default_version: str = "v1.0.0",
        strategy: Optional[str] = None,
        bucket_seconds: Optional[int] = None,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Parse and incrementally add custom JSONL/JSON/plain logs to the active index."""
        events = parse_log_lines(
            raw_text,
            default_service=default_service,
            default_version=default_version,
        )
        if not events:
            return {"ingested_events": 0, "added_chunks": 0, "status": self.status(api_key=api_key)}

        with self._lock:
            strat = strategy or self.strategy
            bucket = bucket_seconds or self.bucket_seconds
            chunks = process_stream(events, strategy=strat, bucket_seconds=bucket)
            added = self.index.add_chunks(chunks)
            self.raw_events_count += len(events)
            self._revision += 1
            transitions = self.index.deploy_transitions()
            if transitions:
                self.split_time = transitions[-1]["split_time"]
            if api_key:
                self._resolve_runtime(api_key=api_key)
            return {
                "ingested_events": len(events),
                "candidate_chunks": len(chunks),
                "added_chunks": added,
                "status": self.status(api_key=api_key),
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
        api_key: Optional[str] = None,
    ) -> List[dict[str, Any]]:
        with self._lock:
            idx, _cfg, _source = self._resolve_runtime(api_key=api_key)
            hits = hybrid_retrieve_with_scores(
                idx,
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
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            idx, cfg, key_source = self._resolve_runtime(api_key=api_key)
            target_split = split_time if split_time is not None else self.split_time
            result = run_rca(
                idx,
                question=question,
                split_time=target_split,
                max_iterations=max_iterations,
                top_k=top_k,
                settings=cfg,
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
            "embedding_provider": idx.embedding_provider,
            "key_source": key_source,
            "byok_active": key_source == "byok",
            "degraded_reason": result.get("degraded_reason") or idx.degraded_reason,
            "elapsed_ms": elapsed_ms,
        }

    def status(self, api_key: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            idx, cfg, key_source = self._resolve_runtime(api_key=api_key)
            idx_summary = idx.summary()
            global_metrics = compute_window_metrics(
                idx.chunks,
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
                "gemini_configured": cfg.has_gemini_key,
                "key_source": key_source,
                "byok_active": key_source == "byok",
                "llm_provider": cfg.resolved_llm_provider,
                "llm_model": cfg.gemini_model if cfg.has_gemini_key else "deterministic-offline",
                "embedding_model": cfg.gemini_embedding_model if cfg.has_gemini_key else "hashing",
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
