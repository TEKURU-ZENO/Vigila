"""VIGILIA Core Platform FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select

from backend.agents.orchestrator.workflow import VigiliaAgentOrchestrator
from backend.agents.workers import MultiAgentWorkers
from backend.api.middleware.request_context import RequestContextMiddleware
from backend.api.routes import (
    assets,
    audit,
    auth,
    autonomy,
    command_center,
    config,
    events,
    health,
    intelligence,
    models,
    notifications,
)
from backend.core.config import Settings, get_settings
from backend.core.exceptions import register_exception_handlers
from backend.core.logging import configure_logging, get_logger
from backend.detection.orchestrator import DetectionOrchestrator
from backend.governance.permissions.rbac import Role, hash_password
from backend.governance.safety.guard import SafetyGuard
from backend.ingestion.kafka.deduplicator import EventDeduplicator
from backend.ingestion.kafka.pipeline import InMemoryKafkaBroker, StreamingIngestionEngine
from backend.ingestion.normalizer.normalizer import EventNormalizer
from backend.investigation.incidents.manager import IncidentManager
from backend.memory.store import SecurityMemoryStore
from backend.prediction.risk.prioritizer import PredictiveRiskEngine
from backend.response.orchestrator import AutonomousResponseEngine
from backend.response.policy_engine.engine import PolicyEngine
from backend.storage.elasticsearch.client import ElasticsearchEventStore
from backend.storage.neo4j.client import Neo4jGraphStore
from backend.storage.postgres.database import DatabaseManager
from backend.storage.postgres.models import UserModel
from backend.storage.redis.client import RedisStateStore
from backend.threat_intelligence.enrichment.enricher import ThreatIntelEngine

logger = get_logger(__name__)


def _bootstrap_admin_user(db: DatabaseManager, settings: Settings) -> None:
    """Seed initial SECURITY_ADMIN account in dev/test when none exists."""
    if not settings.bootstrap_admin_username or not settings.bootstrap_admin_password:
        return
    with db.session_factory() as session:
        existing = session.execute(
            select(UserModel).where(UserModel.username == settings.bootstrap_admin_username)
        ).scalar_one_or_none()
        if existing is None:
            admin = UserModel(
                username=settings.bootstrap_admin_username,
                email=f"{settings.bootstrap_admin_username}@vigilia.local",
                password_hash=hash_password(settings.bootstrap_admin_password),
                role=Role.SECURITY_ADMIN.value,
                is_active=True,
            )
            session.add(admin)
            session.commit()
            logger.info("bootstrap_admin_seeded", username=admin.username)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Instantiate and wire the VIGILIA FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.vigilia_log_level)

    db_manager = DatabaseManager(cfg.sqlalchemy_database_url)
    redis_store = RedisStateStore(
        host=cfg.redis_host,
        port=cfg.redis_port,
        password=cfg.redis_password,
        use_memory_fallback=cfg.redis_use_memory_fallback,
        force_memory=cfg.redis_force_memory,
    )
    es_store = ElasticsearchEventStore(
        url=cfg.elasticsearch_url,
        username=cfg.elasticsearch_username,
        password=cfg.elasticsearch_password,
        use_memory_fallback=cfg.elasticsearch_use_memory_fallback,
    )
    safety_guard = SafetyGuard(
        redis_store,
        default_emergency_stop=cfg.vigilia_emergency_stop,
    )
    kafka_broker = InMemoryKafkaBroker()
    ingestion_engine = StreamingIngestionEngine(
        broker=kafka_broker,
        normalizer=EventNormalizer(),
        deduplicator=EventDeduplicator(redis_store),
        es_store=es_store,
    )
    neo4j_store = Neo4jGraphStore(force_memory=cfg.redis_force_memory)
    cyber_graph = neo4j_store.local_graph
    detection_orchestrator = DetectionOrchestrator(
        redis_store=redis_store,
        kafka_broker=kafka_broker,
        es_store=es_store,
    )
    threat_intel = ThreatIntelEngine(cyber_graph=cyber_graph)
    incident_manager = IncidentManager(cyber_graph=cyber_graph, threat_intel=threat_intel)
    predictive_engine = PredictiveRiskEngine()
    policy_engine = PolicyEngine(
        safety_guard=safety_guard,
        autonomy_mode=cfg.vigilia_autonomy_mode,
        max_auto_actions_per_hour=cfg.vigilia_max_auto_actions_per_hour,
    )
    response_engine = AutonomousResponseEngine(
        policy_engine=policy_engine,
        kafka_broker=kafka_broker,
    )
    memory_store = SecurityMemoryStore()
    agent_workers = MultiAgentWorkers(
        detection_orchestrator=detection_orchestrator,
        cyber_graph=cyber_graph,
        threat_intel=threat_intel,
        incident_manager=incident_manager,
        predictive_engine=predictive_engine,
        response_engine=response_engine,
        memory_store=memory_store,
    )
    agent_orchestrator = VigiliaAgentOrchestrator(agent_workers)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db_manager.create_all()
        _bootstrap_admin_user(db_manager, cfg)
        logger.info(
            "vigilia_platform_started",
            env=cfg.vigilia_env,
            autonomy_mode=cfg.vigilia_autonomy_mode.value,
        )
        yield
        neo4j_store.close()
        db_manager.dispose()

    app = FastAPI(
        title="VIGILIA — Autonomous Cyber Defense Intelligence API",
        version="1.0.0",
        description=(
            "Core Platform, Ingestion, Detection, Temporal Graph, Investigation, "
            "Prediction, Autonomous Response & Multi-Agent Command API"
        ),
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.db = db_manager
    app.state.redis = redis_store
    app.state.elasticsearch = es_store
    app.state.safety_guard = safety_guard
    app.state.kafka_broker = kafka_broker
    app.state.ingestion_engine = ingestion_engine
    app.state.neo4j_store = neo4j_store
    app.state.cyber_graph = cyber_graph
    app.state.detection_orchestrator = detection_orchestrator
    app.state.threat_intel = threat_intel
    app.state.incident_manager = incident_manager
    app.state.predictive_engine = predictive_engine
    app.state.policy_engine = policy_engine
    app.state.response_engine = response_engine
    app.state.memory_store = memory_store
    app.state.agent_orchestrator = agent_orchestrator

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)

    # Observability routes (root)
    app.include_router(health.router)

    # Versioned API routes (/api/v1)
    prefix = cfg.vigilia_api_prefix
    app.include_router(auth.router, prefix=prefix)
    app.include_router(assets.router, prefix=prefix)
    app.include_router(config.router, prefix=prefix)
    app.include_router(events.router, prefix=prefix)
    app.include_router(models.router, prefix=prefix)
    app.include_router(audit.router, prefix=prefix)
    app.include_router(notifications.router, prefix=prefix)
    app.include_router(intelligence.router, prefix=prefix)
    app.include_router(autonomy.router, prefix=prefix)
    app.include_router(command_center.router, prefix=prefix)

    return app


def __getattr__(name: str) -> object:
    """Lazily instantiate default app when referenced as backend.api.main:app."""
    if name == "app":
        return create_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
