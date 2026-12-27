"""
stream_processor.py
====================
Stands in for Apache Flink. In production this logic would be a real Flink
job (PyFlink or Java/Scala) doing keyed windowing over the Kafka topic.
Here it's reproduced in plain Python so the whole pipeline runs without a
cluster -- but the WINDOWING LOGIC ITSELF is identical to what you'd deploy
to Flink, so porting is mostly a matter of wrapping these functions in
Flink's ProcessWindowFunction / KeyedStream APIs.

Two responsibilities:
  1. FILTER   - drop low-value noise (health checks, repeated INFO heartbeats)
                before anything gets embedded. This is the single biggest
                cost/latency lever in log RAG.
  2. WINDOW   - group related log lines into "semantic chunks" instead of
                embedding every line individually:
                  - session window: all lines sharing a trace_id
                  - tumbling window: all lines from one (service, 10s bucket)
                Each chunk becomes ONE embedding instead of N.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, List

from log_stream import LogEvent

NOISE_MESSAGES_CONTAINS = ["Health check OK", "Cache hit for key"]


@dataclass
class LogChunk:
    """A semantic window: one or more related LogEvents bundled into a
    single unit of retrieval. This is what actually gets embedded."""
    chunk_id: str
    service: str
    start_time: str
    end_time: str
    deploy_version: str
    error_count: int
    events: List[LogEvent] = field(default_factory=list)

    def as_text(self) -> str:
        """Flattened text representation fed to the embedding model."""
        lines = [f"[{e.timestamp}] {e.level} {e.service}: {e.message}" for e in self.events]
        header = (
            f"Service={self.service} DeployVersion={self.deploy_version} "
            f"Window=[{self.start_time} -> {self.end_time}] ErrorCount={self.error_count}"
        )
        return header + "\n" + "\n".join(lines)


def filter_noise(events: Iterable[LogEvent]) -> Iterable[LogEvent]:
    """Drops repetitive low-signal log lines before they ever reach the
    embedding stage. In Flink this is a simple `.filter()` operator."""
    for e in events:
        if e.level == "INFO" and any(n in e.message for n in NOISE_MESSAGES_CONTAINS):
            continue
        yield e


def session_window_by_trace(events: List[LogEvent]) -> List[LogChunk]:
    """Groups events sharing a trace_id into one chunk -- equivalent to a
    Flink session window keyed on trace_id."""
    groups = defaultdict(list)
    for e in events:
        groups[e.trace_id].append(e)

    chunks = []
    for trace_id, group in groups.items():
        group.sort(key=lambda e: e.timestamp)
        chunks.append(_events_to_chunk(f"trace-{trace_id[:8]}", group))
    return chunks


def tumbling_window_by_service(events: List[LogEvent], bucket_seconds: int = 10) -> List[LogChunk]:
    """Groups events into fixed-size time buckets per service -- equivalent
    to a Flink tumbling event-time window keyed on service."""
    buckets = defaultdict(list)
    for e in events:
        ts = datetime.fromisoformat(e.timestamp)
        bucket_key = (e.service, int(ts.timestamp() // bucket_seconds))
        buckets[bucket_key].append(e)

    chunks = []
    for (service, bucket), group in buckets.items():
        group.sort(key=lambda e: e.timestamp)
        chunk_id = f"{service}-b{bucket}"
        chunks.append(_events_to_chunk(chunk_id, group))
    return chunks


def _events_to_chunk(chunk_id: str, group: List[LogEvent]) -> LogChunk:
    error_count = sum(1 for e in group if e.level == "ERROR")
    # majority deploy_version in the window (usually all the same)
    versions = [e.deploy_version for e in group]
    deploy_version = max(set(versions), key=versions.count)
    return LogChunk(
        chunk_id=chunk_id,
        service=group[0].service,
        start_time=group[0].timestamp,
        end_time=group[-1].timestamp,
        deploy_version=deploy_version,
        error_count=error_count,
        events=group,
    )


def process_stream(events: List[LogEvent], strategy: str = "tumbling") -> List[LogChunk]:
    """Full Flink-equivalent pipeline: filter -> window -> chunk.

    strategy:
      "tumbling" - group by (service, time bucket). Good default for RCA
                   because it preserves "what happened to service X around
                   time Y" locality.
      "session"  - group by trace_id. Better when you care about full
                   request lifecycles across services.
    """
    filtered = list(filter_noise(events))
    if strategy == "session":
        return session_window_by_trace(filtered)
    return tumbling_window_by_service(filtered)
