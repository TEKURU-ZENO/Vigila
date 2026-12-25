"""Kafka streaming ingestion engine with validation, deduplication, retry, and DLQ."""

from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy.orm import Session

from backend.api.schemas.telemetry import DeadLetterEvent
from backend.core.exceptions import SchemaValidationError
from backend.core.logging import get_logger
from backend.core.metrics import (
    EVENTS_DEDUPLICATED_TOTAL,
    EVENTS_DLQ_TOTAL,
    EVENTS_INGESTED_TOTAL,
)
from backend.ingestion.kafka.deduplicator import EventDeduplicator
from backend.ingestion.kafka.topics import KafkaTopic, route_event_topic
from backend.ingestion.normalizer.normalizer import EventNormalizer
from backend.storage.elasticsearch.client import ElasticsearchEventStore
from backend.storage.postgres.models import EventRecordModel

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class KafkaMessage:
    """Message envelope stored on a Kafka topic."""

    topic: str
    key: str
    value: dict[str, Any]
    offset: int


class KafkaBrokerProtocol(Protocol):
    """Minimal Kafka publish/consume protocol supporting live and in-memory brokers."""

    def publish(self, topic: str, key: str, payload: dict[str, Any]) -> None: ...

    def consume(self, topic: str, *, max_messages: int = 100) -> list[KafkaMessage]: ...

    def topic_count(self, topic: str) -> int: ...


class InMemoryKafkaBroker:
    """Deterministic local Kafka broker for development, replay, and automated testing."""

    def __init__(self) -> None:
        self._topics: dict[str, list[KafkaMessage]] = defaultdict(list)
        self._cursors: dict[str, int] = defaultdict(int)

    def publish(self, topic: str, key: str, payload: dict[str, Any]) -> None:
        bucket = self._topics[topic]
        msg = KafkaMessage(topic=topic, key=key, value=payload, offset=len(bucket))
        bucket.append(msg)

    def consume(self, topic: str, *, max_messages: int = 100) -> list[KafkaMessage]:
        bucket = self._topics[topic]
        start = self._cursors[topic]
        batch = bucket[start : start + max_messages]
        self._cursors[topic] = start + len(batch)
        return batch

    def peek(self, topic: str) -> list[KafkaMessage]:
        """Inspect all messages on a topic without advancing consumer offset."""
        return list(self._topics[topic])

    def topic_count(self, topic: str) -> int:
        return len(self._topics[topic])


class ConfluentKafkaBroker:
    """Live Apache Kafka adapter using confluent_kafka Producer/Consumer."""

    def __init__(self, bootstrap_servers: str, *, group_id: str = "vigilia-ingest") -> None:
        from confluent_kafka import Consumer, Producer

        self._producer = Producer({"bootstrap.servers": bootstrap_servers})
        self._consumer = Consumer(
            {
                "bootstrap.servers": bootstrap_servers,
                "group.id": group_id,
                "auto.offset.reset": "earliest",
            }
        )
        self._counts: dict[str, int] = defaultdict(int)

    def publish(self, topic: str, key: str, payload: dict[str, Any]) -> None:
        self._producer.produce(
            topic=topic,
            key=key.encode("utf-8"),
            value=json.dumps(payload, default=str).encode("utf-8"),
        )
        self._producer.flush(timeout=5.0)
        self._counts[topic] += 1

    def consume(self, topic: str, *, max_messages: int = 100) -> list[KafkaMessage]:
        self._consumer.subscribe([topic])
        messages: list[KafkaMessage] = []
        for _ in range(max_messages):
            msg = self._consumer.poll(timeout=0.1)
            if msg is None or msg.error():
                break
            raw_val = msg.value()
            if raw_val is None:
                continue
            messages.append(
                KafkaMessage(
                    topic=topic,
                    key=(msg.key() or b"").decode("utf-8", errors="replace"),
                    value=json.loads(raw_val.decode("utf-8")),
                    offset=int(msg.offset()),
                )
            )
        return messages

    def topic_count(self, topic: str) -> int:
        return self._counts[topic]


@dataclass(slots=True)
class IngestionOutcome:
    """Result summary for a batch ingested through StreamingIngestionEngine."""

    accepted: int = 0
    deduplicated: int = 0
    dlq: int = 0
    event_ids: list[str] | None = None

    def __post_init__(self) -> None:
        if self.event_ids is None:
            self.event_ids = []


class StreamingIngestionEngine:
    """End-to-end Layer 2 ingestion pipeline: normalize -> deduplicate -> Kafka -> ES/DB + DLQ."""

    def __init__(
        self,
        *,
        broker: KafkaBrokerProtocol,
        normalizer: EventNormalizer,
        deduplicator: EventDeduplicator,
        es_store: ElasticsearchEventStore,
        max_retries: int = 3,
        retry_backoff_seconds: float = 0.01,
    ) -> None:
        self.broker = broker
        self.normalizer = normalizer
        self.deduplicator = deduplicator
        self.es_store = es_store
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.dlq_records: list[DeadLetterEvent] = []

    def _publish_with_retry(self, topic: str, key: str, payload: dict[str, Any]) -> None:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                self.broker.publish(topic, key, payload)
                return
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_backoff_seconds * (2**attempt))
        assert last_exc is not None
        raise last_exc

    def _route_to_dlq(
        self,
        *,
        source_topic: KafkaTopic,
        reason: str,
        raw_payload: dict[str, Any],
    ) -> DeadLetterEvent:
        dlq_topic = source_topic.dlq_name()
        dlq_event = DeadLetterEvent(
            dlq_id=f"dlq_{uuid.uuid4().hex[:16]}",
            source_topic=source_topic.value,
            dlq_topic=dlq_topic,
            reason=reason,
            raw_payload=raw_payload,
        )
        self.dlq_records.append(dlq_event)
        try:
            self.broker.publish(dlq_topic, dlq_event.dlq_id, dlq_event.model_dump(mode="json"))
        except Exception:
            logger.exception("dlq_publish_failed", dlq_topic=dlq_topic)
        EVENTS_DLQ_TOTAL.labels(topic=source_topic.value, reason=reason[:48]).inc()
        return dlq_event

    def ingest_batch(
        self,
        *,
        collector: str,
        records: list[dict[str, Any]],
        sensor_id: str = "default_sensor",
        db_session: Session | None = None,
    ) -> IngestionOutcome:
        """Process raw records through normalization, deduplication, Kafka publish, and storage."""
        outcome = IngestionOutcome()
        raw_topic = KafkaTopic.NETWORK_RAW

        for record in records:
            # 1. Record raw telemetry provenance on raw topic (non-fatal if payload invalid)
            try:
                event = self.normalizer.normalize(collector, record, sensor_id=sensor_id)
            except SchemaValidationError as exc:
                self._route_to_dlq(
                    source_topic=raw_topic,
                    reason=exc.message,
                    raw_payload=record,
                )
                outcome.dlq += 1
                continue

            target_topic = route_event_topic(event)

            # 2. Sliding-window deduplication
            if self.deduplicator.is_duplicate(event):
                EVENTS_DEDUPLICATED_TOTAL.labels(topic=target_topic.value).inc()
                outcome.deduplicated += 1
                continue

            # 3. Publish to Kafka topic with retry
            serialized = event.model_dump(mode="json")
            try:
                self._publish_with_retry(target_topic.value, event.source_entity, serialized)
            except Exception as exc:
                self._route_to_dlq(
                    source_topic=target_topic,
                    reason=f"kafka_publish_failed: {exc}",
                    raw_payload=serialized,
                )
                outcome.dlq += 1
                continue

            # 4. Index in Elasticsearch and register metadata in PostgreSQL Event Registry
            es_index = f"vigilia-{target_topic.value.replace('.', '-')}"
            self.es_store.index_event(es_index, event.event_id, serialized)

            if db_session is not None:
                db_record = EventRecordModel(
                    event_id=event.event_id,
                    schema_version=event.schema_version,
                    timestamp=event.timestamp,
                    source_type=event.source_type.value,
                    event_type=event.event_type,
                    source_entity=event.source_entity,
                    destination_entity=event.destination_entity,
                    protocol=event.protocol,
                    features_json=event.features,
                    provenance_json=event.provenance.model_dump(mode="json"),
                    topic=target_topic.value,
                )
                db_session.add(db_record)

            EVENTS_INGESTED_TOTAL.labels(
                source_type=event.source_type.value,
                topic=target_topic.value,
            ).inc()
            outcome.accepted += 1
            assert outcome.event_ids is not None
            outcome.event_ids.append(event.event_id)

        if db_session is not None and outcome.accepted > 0:
            db_session.commit()

        return outcome
