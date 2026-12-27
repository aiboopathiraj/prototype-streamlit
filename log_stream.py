"""
log_stream.py
=============
Produces the raw log stream that Kafka would normally carry.

Two modes:
  - SIMULATE (default): generates realistic log events in-process, no infra needed.
  - KAFKA: if you have a real Kafka broker, set KAFKA_BOOTSTRAP env var and this
           will produce/consume from a real topic using kafka-python.

The point: everything downstream (stream_processor.py, embedding_store.py, etc.)
only depends on the `LogEvent` shape below, so swapping simulate -> real Kafka
requires zero changes to the RAG logic.
"""

import os
import json
import random
import time
import uuid
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta, timezone
from typing import Iterator, Optional


@dataclass
class LogEvent:
    timestamp: str          # ISO8601
    service: str             # e.g. "payment-service"
    level: str                # INFO / WARN / ERROR
    trace_id: str            # correlates lines belonging to one request
    message: str
    deploy_version: str      # which deploy produced this log
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self))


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

# We simulate a deploy happening partway through the stream, after which
# payment-service starts failing more often -- this is the "root cause"
# the RCA agent is meant to discover.
DEPLOY_EVENT_INDEX = 400
OLD_VERSION = "v2.3.1"
NEW_VERSION = "v2.4.0"


def _make_event(i: int, base_time: datetime) -> LogEvent:
    service = random.choice(SERVICES)
    ts = base_time + timedelta(milliseconds=i * 50)
    deploy_version = NEW_VERSION if i >= DEPLOY_EVENT_INDEX else OLD_VERSION

    # After the deploy, payment-service error rate spikes (simulated regression)
    if service == "payment-service" and i >= DEPLOY_EVENT_INDEX:
        is_error = random.random() < 0.35   # 35% error rate post-deploy
    elif service == "payment-service":
        is_error = random.random() < 0.03   # 3% baseline error rate
    else:
        is_error = random.random() < 0.02

    if is_error:
        level = "ERROR"
        msg = random.choice(ERROR_MESSAGES).format(
            ms=random.randint(2000, 9000),
            n=random.randint(45, 60),
            txn=str(uuid.uuid4())[:8],
        )
    else:
        level = random.choices(["INFO", "WARN"], weights=[0.9, 0.1])[0]
        msg = random.choice(NORMAL_MESSAGES).format(
            ms=random.randint(10, 300),
            key=f"k{random.randint(1,999)}",
            user=f"u{random.randint(1,9999)}",
        )

    return LogEvent(
        timestamp=ts.isoformat(),
        service=service,
        level=level,
        trace_id=str(uuid.uuid4()),
        message=msg,
        deploy_version=deploy_version,
    )


def simulate_stream(n_events: int = 1000, seed: Optional[int] = 42) -> Iterator[LogEvent]:
    """Yields n_events LogEvents, simulating a deploy-triggered regression midway."""
    if seed is not None:
        random.seed(seed)
    base_time = datetime.now(timezone.utc) - timedelta(seconds=n_events * 0.05)
    for i in range(n_events):
        yield _make_event(i, base_time)


# ---------------------------------------------------------------------------
# REAL KAFKA MODE (optional)
# ---------------------------------------------------------------------------

def kafka_producer_loop(topic: str = "app-logs", n_events: int = 1000):
    """Pushes simulated events onto a real Kafka topic. Requires kafka-python
    and a reachable broker at KAFKA_BOOTSTRAP (e.g. 'localhost:9092')."""
    from kafka import KafkaProducer  # local import so simulate mode has no hard dep

    bootstrap = os.environ["KAFKA_BOOTSTRAP"]
    producer = KafkaProducer(
        bootstrap_servers=bootstrap,
        value_serializer=lambda v: v.encode("utf-8"),
    )
    for event in simulate_stream(n_events):
        producer.send(topic, event.to_json())
        time.sleep(0.001)
    producer.flush()


def kafka_consumer_iter(topic: str = "app-logs") -> Iterator[LogEvent]:
    """Consumes real Kafka events and yields them as LogEvent objects."""
    from kafka import KafkaConsumer

    bootstrap = os.environ["KAFKA_BOOTSTRAP"]
    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset="earliest",
    )
    for msg in consumer:
        yield LogEvent(**msg.value)


def get_stream(n_events: int = 1000) -> Iterator[LogEvent]:
    """Entry point used by the rest of the pipeline. Picks simulate vs real
    Kafka automatically based on whether KAFKA_BOOTSTRAP is set."""
    if os.environ.get("KAFKA_BOOTSTRAP"):
        yield from kafka_consumer_iter()
    else:
        yield from simulate_stream(n_events)
