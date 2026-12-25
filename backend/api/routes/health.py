"""Health check and Prometheus observability endpoints."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.api.deps import get_db_session, get_es_store, get_redis_store
from backend.api.schemas.common import HealthStatus
from backend.core.metrics import render_prometheus_metrics
from backend.storage.elasticsearch.client import ElasticsearchEventStore
from backend.storage.redis.client import RedisStateStore

router = APIRouter(tags=["observability"])


@router.get("/health/live", response_model=HealthStatus)
def liveness() -> HealthStatus:
    """Process liveness probe."""
    return HealthStatus(status="alive", timestamp=datetime.now(UTC))


@router.get("/health/ready", response_model=HealthStatus)
def readiness(
    response: Response,
    db: Session = Depends(get_db_session),
    redis_store: RedisStateStore = Depends(get_redis_store),
    es_store: ElasticsearchEventStore = Depends(get_es_store),
) -> HealthStatus:
    """Readiness probe verifying relational DB, Redis, and Elasticsearch connectivity."""
    deps: dict[str, str] = {}
    healthy = True

    try:
        db.execute(text("SELECT 1"))
        deps["database"] = "ok"
    except Exception:
        deps["database"] = "unavailable"
        healthy = False

    if redis_store.ping():
        deps["redis"] = "ok_memory" if redis_store.using_memory else "ok"
    else:
        deps["redis"] = "unavailable"
        healthy = False

    if es_store.ping():
        deps["elasticsearch"] = "ok_memory" if es_store.using_memory else "ok"
    else:
        deps["elasticsearch"] = "unavailable"
        healthy = False

    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthStatus(
        status="ready" if healthy else "degraded",
        timestamp=datetime.now(UTC),
        dependencies=deps,
    )


@router.get("/metrics")
def prometheus_metrics() -> Response:
    """Expose Prometheus metrics scrape endpoint."""
    return Response(
        content=render_prometheus_metrics(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
