"""Prometheus instrumentation metrics for VIGILIA."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

REGISTRY = CollectorRegistry()

HTTP_REQUESTS_TOTAL = Counter(
    "vigilia_http_requests_total",
    "Total HTTP requests handled by VIGILIA API",
    labelnames=("method", "path", "status_code"),
    registry=REGISTRY,
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "vigilia_http_request_duration_seconds",
    "HTTP request latency in seconds",
    labelnames=("method", "path"),
    registry=REGISTRY,
)

EVENTS_INGESTED_TOTAL = Counter(
    "vigilia_events_ingested_total",
    "Total canonical telemetry events ingested",
    labelnames=("source_type", "topic"),
    registry=REGISTRY,
)

EVENTS_DEDUPLICATED_TOTAL = Counter(
    "vigilia_events_deduplicated_total",
    "Total duplicate telemetry events filtered by deduplicator",
    labelnames=("topic",),
    registry=REGISTRY,
)

EVENTS_DLQ_TOTAL = Counter(
    "vigilia_events_dlq_total",
    "Total invalid or failed telemetry events routed to Dead Letter Queue",
    labelnames=("topic", "reason"),
    registry=REGISTRY,
)

AUDIT_ENTRIES_TOTAL = Counter(
    "vigilia_audit_entries_total",
    "Total immutable audit log entries written",
    labelnames=("action",),
    registry=REGISTRY,
)

EMERGENCY_STOP_ACTIVE = Gauge(
    "vigilia_emergency_stop_active",
    "Whether global Emergency Stop is active (1=active, 0=inactive)",
    registry=REGISTRY,
)


def render_prometheus_metrics() -> bytes:
    """Render all VIGILIA Prometheus metrics in text exposition format."""
    return generate_latest(REGISTRY)
