"""Neo4jGraphStore supporting live Neo4j Cypher persistence and local TemporalCyberGraph fallback."""

from __future__ import annotations

from typing import Any

from backend.core.logging import get_logger
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph, TemporalEdgeRecord

logger = get_logger(__name__)


class Neo4jGraphStore:
    """Bridges TemporalCyberGraph with Neo4j Cypher persistence and historical querying."""

    SCHEMA_INDEX_QUERIES: tuple[str, ...] = (
        "CREATE CONSTRAINT vigilia_entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.node_id IS UNIQUE",
        "CREATE INDEX vigilia_entity_type IF NOT EXISTS FOR (n:Entity) ON (n.node_type)",
        "CREATE INDEX vigilia_entity_risk IF NOT EXISTS FOR (n:Entity) ON (n.risk_score)",
    )

    def __init__(
        self,
        *,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str | None = None,
        use_memory_fallback: bool = True,
        force_memory: bool = False,
    ) -> None:
        self.local_graph = TemporalCyberGraph()
        self._driver: Any = None
        self.using_memory = False

        if force_memory:
            self.using_memory = True
            return

        try:
            from neo4j import GraphDatabase

            auth = (user, password) if password is not None else None
            driver = GraphDatabase.driver(uri, auth=auth)
            driver.verify_connectivity()
            self._driver = driver
            self.ensure_schema()
        except Exception as exc:
            if not use_memory_fallback:
                raise RuntimeError(f"Neo4j unreachable at {uri}: {exc}") from exc
            self.using_memory = True
            logger.info("neo4j_memory_fallback_enabled", uri=uri)

    def ensure_schema(self) -> None:
        """Apply Neo4j constraints and indexes."""
        if self._driver is None:
            return
        with self._driver.session() as session:
            for query in self.SCHEMA_INDEX_QUERIES:
                session.run(query)

    @staticmethod
    def build_upsert_edge_cypher(edge: TemporalEdgeRecord) -> tuple[str, dict[str, Any]]:
        """Generate parameterized Cypher MERGE query preserving temporal edge provenance."""
        rel_type = edge.edge_type.value
        cypher = (
            "MERGE (s:Entity {node_id: $src_id}) "
            "MERGE (d:Entity {node_id: $dst_id}) "
            f"MERGE (s)-[r:{rel_type}]->(d) "
            "ON CREATE SET r.first_observed = $first_observed, "
            "r.last_observed = $last_observed, "
            "r.source_event_ids = $source_event_ids, "
            "r.confidence = $confidence "
            "ON MATCH SET r.last_observed = $last_observed, "
            "r.confidence = CASE WHEN $confidence > r.confidence THEN $confidence ELSE r.confidence END"
        )
        params = {
            "src_id": edge.src_id,
            "dst_id": edge.dst_id,
            "first_observed": edge.first_observed.isoformat(),
            "last_observed": edge.last_observed.isoformat(),
            "source_event_ids": list(edge.source_event_ids),
            "confidence": float(edge.confidence),
        }
        return cypher, params

    def persist_edge(self, edge: TemporalEdgeRecord) -> None:
        """Persist a temporal edge record to Neo4j if connected."""
        if self._driver is None:
            return
        cypher, params = self.build_upsert_edge_cypher(edge)
        with self._driver.session() as session:
            session.run(cypher, **params)

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
