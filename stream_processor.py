"""
stream_processor.py
===================
Flink-equivalent log stream filter, semantic windowing, deploy-boundary
detection, and exact full-window quantitative metrics computation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, List, Optional

from log_stream import LogEvent

NOISE_MESSAGES_CONTAINS = ["Health check OK", "Cache hit for key"]


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


@dataclass
class LogChunk:
    """A semantic window: related LogEvents bundled into one retrieval unit."""

    chunk_id: str
    service: str
    start_time: str
    end_time: str
    deploy_version: str
    error_count: int
    events: List[LogEvent] = field(default_factory=list)

    @property
    def trace_ids(self) -> List[str]:
        seen: dict[str, None] = {}
        for event in self.events:
            seen[event.trace_id] = None
        return list(seen.keys())

    @property
    def error_rate(self) -> float:
        return round(self.error_count / len(self.events), 4) if self.events else 0.0

    def as_text(self) -> str:
        """Flattened full text representation for BM25 and LLM citation prompts."""
        lines = [
            f"[{e.timestamp}] {e.level} {e.service} trace={e.trace_id[:8]}: {e.message}"
            for e in self.events
        ]
        header = (
            f"Service={self.service} DeployVersion={self.deploy_version} "
            f"Window=[{self.start_time} -> {self.end_time}] "
            f"EventCount={len(self.events)} ErrorCount={self.error_count}"
        )
        return header + "\n" + "\n".join(lines)

    def as_embedding_text(self, max_chars: int = 700) -> str:
        """Compact deduplicated summary for embedding APIs (keeps free-tier TPM low)."""
        header = (
            f"Service={self.service} Version={self.deploy_version} "
            f"Events={len(self.events)} Errors={self.error_count}"
        )
        counts: Counter[tuple[str, str, str]] = Counter(
            (e.level, e.service, e.message) for e in self.events
        )
        priority = {"CRITICAL": 0, "FATAL": 0, "ERROR": 1, "WARN": 2, "INFO": 3}
        ordered = sorted(
            counts.items(),
            key=lambda item: (priority.get(item[0][0], 4), -item[1]),
        )
        lines = [header]
        used = len(header)
        for (level, service, message), cnt in ordered:
            entry = f"{cnt}x {level} {service}: {message}"
            if used + len(entry) + 1 > max_chars:
                break
            lines.append(entry)
            used += len(entry) + 1
        return "\n".join(lines)

    def to_dict(self, include_events: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "service": self.service,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "deploy_version": self.deploy_version,
            "event_count": len(self.events),
            "error_count": self.error_count,
            "error_rate": self.error_rate,
            "trace_ids": self.trace_ids,
            "preview": self.events[0].message if self.events else "",
        }
        if include_events:
            payload["events"] = [e.to_dict() for e in self.events]
            payload["text"] = self.as_text()
        return payload


def filter_noise(
    events: Iterable[LogEvent],
    noise_substrings: Optional[List[str]] = None,
) -> Iterable[LogEvent]:
    """Drop repetitive low-signal INFO lines before reaching embedding."""
    patterns = noise_substrings if noise_substrings is not None else NOISE_MESSAGES_CONTAINS
    for event in events:
        if event.level == "INFO" and any(pattern in event.message for pattern in patterns):
            continue
        yield event


def session_window_by_trace(events: List[LogEvent]) -> List[LogChunk]:
    """Group events sharing a `trace_id`, split if deploy_version changes."""
    groups: dict[tuple[str, str], List[LogEvent]] = defaultdict(list)
    for event in events:
        groups[(event.trace_id, event.deploy_version)].append(event)

    chunks: List[LogChunk] = []
    for (trace_id, deploy_version), group in groups.items():
        group.sort(key=lambda e: e.timestamp)
        services = Counter(e.service for e in group)
        dominant_service = services.most_common(1)[0][0]
        chunks.append(_events_to_chunk(f"trace-{trace_id[:8]}-{deploy_version}", group, service_override=dominant_service))
    chunks.sort(key=lambda c: c.start_time)
    return chunks


def tumbling_window_by_service(events: List[LogEvent], bucket_seconds: int = 10) -> List[LogChunk]:
    """Group events into fixed-size time buckets keyed by `(service, bucket, deploy_version)`.

    Splitting on `deploy_version` guarantees a bucket never mixes pre-deploy and
    post-deploy events across `split_time`.
    """
    buckets: dict[tuple[str, int, str], List[LogEvent]] = defaultdict(list)
    for event in events:
        ts = _parse_iso(event.timestamp)
        bucket_idx = int(ts.timestamp() // bucket_seconds)
        buckets[(event.service, bucket_idx, event.deploy_version)].append(event)

    chunks: List[LogChunk] = []
    for (service, bucket_idx, deploy_version), group in buckets.items():
        group.sort(key=lambda e: e.timestamp)
        chunk_id = f"{service}-b{bucket_idx}-{deploy_version}"
        chunks.append(_events_to_chunk(chunk_id, group))
    chunks.sort(key=lambda c: (c.start_time, c.service))
    return chunks


def _events_to_chunk(
    chunk_id: str,
    group: List[LogEvent],
    service_override: Optional[str] = None,
) -> LogChunk:
    error_count = sum(1 for e in group if e.level in {"ERROR", "CRITICAL", "FATAL"})
    versions = [e.deploy_version for e in group]
    deploy_version = max(set(versions), key=versions.count)
    return LogChunk(
        chunk_id=chunk_id,
        service=service_override or group[0].service,
        start_time=group[0].timestamp,
        end_time=group[-1].timestamp,
        deploy_version=deploy_version,
        error_count=error_count,
        events=group,
    )


def process_stream(
    events: Iterable[LogEvent],
    strategy: str = "tumbling",
    bucket_seconds: int = 10,
) -> List[LogChunk]:
    """Full Flink-equivalent pipeline: filter -> window -> semantic chunks."""
    filtered = list(filter_noise(events))
    if strategy == "session":
        return session_window_by_trace(filtered)
    return tumbling_window_by_service(filtered, bucket_seconds=bucket_seconds)


def detect_deploy_transitions(chunks: List[LogChunk]) -> List[dict[str, Any]]:
    """Detect timestamps where deploy_version shifts in chronological chunk order."""
    if not chunks:
        return []
    ordered = sorted(chunks, key=lambda c: c.start_time)
    transitions: List[dict[str, Any]] = []
    seen_versions: set[str] = set()
    prev_version: Optional[str] = None

    for chunk in ordered:
        ver = chunk.deploy_version
        if prev_version is None:
            prev_version = ver
            seen_versions.add(ver)
            continue
        if ver != prev_version and ver not in seen_versions:
            transitions.append(
                {
                    "split_time": chunk.start_time,
                    "from_version": prev_version,
                    "to_version": ver,
                    "service": chunk.service,
                }
            )
            seen_versions.add(ver)
            prev_version = ver
    return transitions


def compute_window_metrics(
    chunks: List[LogChunk],
    service: Optional[str] = None,
    split_time: Optional[str] = None,
) -> dict[str, Any]:
    """Compute unbiased full-window telemetry across all matching chunks."""
    scoped = [c for c in chunks if not service or c.service == service]
    if split_time:
        split_dt = _parse_iso(split_time)
        baseline = [c for c in scoped if _parse_iso(c.end_time) < split_dt]
        recent = [c for c in scoped if _parse_iso(c.start_time) >= split_dt]
        # Fallback for session chunks that may overlap split_time
        straddlers = [
            c for c in scoped if _parse_iso(c.start_time) < split_dt <= _parse_iso(c.end_time)
        ]
        recent.extend(straddlers)
    else:
        ordered = sorted(scoped, key=lambda c: c.start_time)
        midpoint = len(ordered) // 2
        baseline = ordered[:midpoint]
        recent = ordered[midpoint:]

    def _agg(window_chunks: List[LogChunk]) -> tuple[int, int, float, List[str]]:
        total_events = sum(len(c.events) for c in window_chunks)
        total_errors = sum(c.error_count for c in window_chunks)
        rate = round(total_errors / total_events, 4) if total_events else 0.0
        versions = sorted({c.deploy_version for c in window_chunks})
        return total_events, total_errors, rate, versions

    b_events, b_errors, b_rate, b_versions = _agg(baseline)
    r_events, r_errors, r_rate, r_versions = _agg(recent)

    error_msg_counts: Counter[str] = Counter()
    service_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"events": 0, "errors": 0})
    for chunk in recent:
        for ev in chunk.events:
            service_stats[ev.service]["events"] += 1
            if ev.level in {"ERROR", "CRITICAL", "FATAL"}:
                service_stats[ev.service]["errors"] += 1
                error_msg_counts[ev.message] += 1

    return {
        "scope_service": service or "all-services",
        "split_time": split_time,
        "baseline_chunks_total": len(baseline),
        "recent_chunks_total": len(recent),
        "baseline_events": b_events,
        "baseline_errors": b_errors,
        "baseline_error_rate": b_rate,
        "recent_events": r_events,
        "recent_errors": r_errors,
        "recent_error_rate": r_rate,
        "error_rate_delta": round(r_rate - b_rate, 4),
        "baseline_deploy_versions": b_versions,
        "recent_deploy_versions": r_versions,
        "deploy_version_changed": bool(b_versions and r_versions and set(b_versions) != set(r_versions)),
        "top_recent_errors": [
            {"message": msg, "count": cnt} for msg, cnt in error_msg_counts.most_common(5)
        ],
        "service_breakdown": {
            svc: {
                "events": st["events"],
                "errors": st["errors"],
                "error_rate": round(st["errors"] / st["events"], 4) if st["events"] else 0.0,
            }
            for svc, st in sorted(service_stats.items())
        },
    }
