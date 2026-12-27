"""
log_stream.py
=============
Produces and parses the raw log stream that Kafka would normally carry.

Modes:
  - SIMULATE (default): generates realistic multi-service, trace-correlated log
    events in-process with a deploy-triggered regression at DEPLOY_EVENT_INDEX.
  - CUSTOM / JSONL / TEXT: parses user-supplied application logs into LogEvent
    records for live UI or API ingestion.
  - KAFKA: consumes from a real topic via `kafka-python` when KAFKA_BOOTSTRAP
    is configured.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, List, Optional


@dataclass
class LogEvent:
    timestamp: str           # ISO8601
    service: str             # e.g. "payment-service"
    level: str               # INFO / WARN / ERROR
    trace_id: str            # correlates lines belonging to one request
    message: str
    deploy_version: str      # which deploy produced this log
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LogEvent":
        ts = str(data.get("timestamp") or datetime.now(timezone.utc).isoformat()).strip()
        if ts.endswith("Z"):
            ts = ts[:-1] + "+00:00"
        try:
            datetime.fromisoformat(ts)
            normalized_ts = ts
        except ValueError:
            parsed_dt = None
            for fmt in ("%d/%m/%YT%H:%M:%S", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                try:
                    parsed_dt = datetime.strptime(ts, fmt).replace(tzinfo=timezone.utc)
                    break
                except ValueError:
                    continue
            if parsed_dt is None:
                raise
            normalized_ts = parsed_dt.isoformat()
        return cls(
            timestamp=normalized_ts,
            service=str(data.get("service") or "unknown-service"),
            level=str(data.get("level") or "INFO").upper(),
            trace_id=str(data.get("trace_id") or uuid.uuid4()),
            message=str(data.get("message") or ""),
            deploy_version=str(data.get("deploy_version") or "v1.0.0"),
            extra=dict(data.get("extra") or {}),
        )


# ---------------------------------------------------------------------------
# SIMULATE MODE
# ---------------------------------------------------------------------------

SERVICES = ["payment-service", "order-service", "auth-service", "inventory-service"]

NORMAL_MESSAGES = [
    "Request processed successfully in {ms}ms",
    "Health check OK",
    "Cache hit for key {key}",
    "User {user} authenticated",
]

ERROR_MESSAGES = [
    "Payment gateway timeout after {ms}ms connecting to upstream",
    "NullPointerException in PaymentValidator.validate()",
    "DB connection pool exhausted (active={n}, max=50)",
    "Retry limit exceeded for transaction {txn}",
    "Circuit breaker OPEN for downstream service card-processor",
]

ORDER_UPSTREAM_WARN = [
    "Slow downstream response from payment-service for transaction {txn} ({ms}ms)",
    "Retrying checkout call to payment-service for transaction {txn}",
]

# Deploy occurs at index 400; payment-service error rate jumps from ~3% to ~35%.
DEPLOY_EVENT_INDEX = 400
OLD_VERSION = "v2.3.1"
NEW_VERSION = "v2.4.0"

# Deterministic epoch-aligned baseline anchor for repeatable simulation & testing
_DETERMINISTIC_BASE_TIME = datetime(2026, 12, 27, 9, 0, 0, tzinfo=timezone.utc)


def _deterministic_uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128)))


def simulate_stream(
    n_events: int = 1000,
    seed: Optional[int] = 42,
    base_time: Optional[datetime] = None,
    live: bool = False,
) -> Iterator[LogEvent]:
    """Yield `n_events` LogEvents simulating correlated microservice traces
    with a deploy regression at DEPLOY_EVENT_INDEX (or proportional index
    when `n_events <= DEPLOY_EVENT_INDEX`).
    """
    rng = random.Random(seed) if seed is not None else random.Random()
    if base_time is None:
        if live or seed is None:
            base_time = datetime.now(timezone.utc) - timedelta(seconds=n_events * 0.05)
        else:
            base_time = _DETERMINISTIC_BASE_TIME

    split_idx = DEPLOY_EVENT_INDEX if n_events > DEPLOY_EVENT_INDEX else max(1, int(n_events * 0.4))

    i = 0
    while i < n_events:
        # Build correlated multi-service traces (2-4 events sharing one trace_id)
        # so both `tumbling` and `session` window strategies preserve rich context.
        trace_id = _deterministic_uuid(rng)
        trace_steps = min(rng.choice([2, 3, 4]), n_events - i)
        flow_services = rng.sample(SERVICES, k=trace_steps)
        if "payment-service" not in flow_services and rng.random() < 0.6:
            flow_services[-1] = "payment-service"

        txn = _deterministic_uuid(rng)[:8]
        for step_idx, service in enumerate(flow_services):
            idx = i + step_idx
            ts = base_time + timedelta(milliseconds=idx * 50)
            deploy_version = NEW_VERSION if idx >= split_idx else OLD_VERSION

            if service == "payment-service" and idx >= split_idx:
                is_error = rng.random() < 0.35
            elif service == "payment-service":
                is_error = rng.random() < 0.03
            else:
                is_error = rng.random() < 0.02

            if is_error:
                level = "ERROR"
                msg = rng.choice(ERROR_MESSAGES).format(
                    ms=rng.randint(2000, 9000),
                    n=rng.randint(45, 60),
                    txn=txn,
                )
            elif (
                service == "order-service"
                and idx >= split_idx
                and "payment-service" in flow_services
                and rng.random() < 0.25
            ):
                level = "WARN"
                msg = rng.choice(ORDER_UPSTREAM_WARN).format(
                    ms=rng.randint(1500, 4500),
                    txn=txn,
                )
            else:
                level = rng.choices(["INFO", "WARN"], weights=[0.9, 0.1])[0]
                msg = rng.choice(NORMAL_MESSAGES).format(
                    ms=rng.randint(10, 300),
                    key=f"k{rng.randint(1, 999)}",
                    user=f"u{rng.randint(1, 9999)}",
                )

            yield LogEvent(
                timestamp=ts.isoformat(),
                service=service,
                level=level,
                trace_id=trace_id,
                message=msg,
                deploy_version=deploy_version,
            )

        i += trace_steps


# ---------------------------------------------------------------------------
# PARSING USER / CUSTOM LOGS
# ---------------------------------------------------------------------------

_TEXT_LOG_PATTERN = re.compile(
    r"^(?:\[(?P<ts>[^\]]+)\]\s*)?"
    r"(?P<level>DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\s+"
    r"(?:(?P<service>[a-zA-Z0-9_.-]+):\s*)?"
    r"(?P<message>.+)$"
)


def parse_log_lines(
    raw_text: str,
    default_service: str = "custom-service",
    default_version: str = "v1.0.0",
) -> List[LogEvent]:
    """Parse JSON array, JSONL, or plain-text log lines into LogEvent objects."""
    stripped = raw_text.strip()
    if not stripped:
        return []

    if stripped.startswith("["):
        try:
            payload = json.loads(stripped)
            if isinstance(payload, list):
                return [LogEvent.from_dict(item) for item in payload if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass

    events: List[LogEvent] = []
    base_ts = datetime.now(timezone.utc)
    for idx, raw_line in enumerate(stripped.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("{"):
            events.append(LogEvent.from_dict(json.loads(line)))
            continue

        match = _TEXT_LOG_PATTERN.match(line)
        fallback_ts = (base_ts + timedelta(milliseconds=idx * 50)).isoformat()
        if match:
            ts = match.group("ts") or fallback_ts
            level = match.group("level").upper()
            if level == "WARNING":
                level = "WARN"
            service = match.group("service") or default_service
            message = match.group("message").strip()
        else:
            ts = fallback_ts
            level = "ERROR" if any(k in line.lower() for k in ("error", "exception", "timeout", "fail")) else "INFO"
            service = default_service
            message = line

        events.append(
            LogEvent.from_dict(
                {
                    "timestamp": ts,
                    "service": service,
                    "level": level,
                    "trace_id": str(uuid.uuid4()),
                    "message": message,
                    "deploy_version": default_version,
                }
            )
        )
    return events


# ---------------------------------------------------------------------------
# REAL KAFKA MODE (optional)
# ---------------------------------------------------------------------------

def kafka_producer_loop(topic: str = "app-logs", n_events: int = 1000) -> None:
    """Push simulated events onto a real Kafka topic."""
    from kafka import KafkaProducer

    bootstrap = os.environ["KAFKA_BOOTSTRAP"]
    producer = KafkaProducer(
        bootstrap_servers=bootstrap,
        value_serializer=lambda v: v.encode("utf-8"),
    )
    for event in simulate_stream(n_events):
        producer.send(topic, event.to_json())
        time.sleep(0.001)
    producer.flush()


def kafka_consumer_iter(
    topic: str = "app-logs",
    max_messages: Optional[int] = None,
    consumer_timeout_ms: int = 1500,
) -> Iterator[LogEvent]:
    """Consume real Kafka events with bounded polling timeout."""
    from kafka import KafkaConsumer

    bootstrap = os.environ["KAFKA_BOOTSTRAP"]
    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset="earliest",
        consumer_timeout_ms=consumer_timeout_ms,
    )
    try:
        for count, msg in enumerate(consumer, start=1):
            yield LogEvent.from_dict(msg.value)
            if max_messages is not None and count >= max_messages:
                break
    finally:
        consumer.close()


def get_stream(n_events: int = 1000, topic: str = "app-logs") -> Iterator[LogEvent]:
    """Pick Kafka consumer vs deterministic simulator based on KAFKA_BOOTSTRAP."""
    if os.environ.get("KAFKA_BOOTSTRAP"):
        yield from kafka_consumer_iter(topic=topic, max_messages=n_events)
    else:
        yield from simulate_stream(n_events)
