"""Elasticsearch indexing adapter with in-memory searchable fallback for dev/tests."""

from __future__ import annotations

from typing import Any

from backend.core.logging import get_logger

logger = get_logger(__name__)


class ElasticsearchEventStore:
    """Indexes and queries normalized telemetry events in Elasticsearch or memory."""

    def __init__(
        self,
        *,
        url: str = "http://localhost:9200",
        username: str | None = None,
        password: str | None = None,
        use_memory_fallback: bool = True,
    ) -> None:
        self._client: Any = None
        self._memory_indices: dict[str, dict[str, dict[str, Any]]] = {}
        self.using_memory = False

        try:
            from elasticsearch import Elasticsearch

            auth = (username, password) if username and password else None
            client = Elasticsearch(url, basic_auth=auth, request_timeout=1)
            if not client.ping():
                raise ConnectionError("Elasticsearch ping returned False")
            self._client = client
        except Exception as exc:
            if not use_memory_fallback:
                raise RuntimeError(f"Elasticsearch unreachable at {url}: {exc}") from exc
            self.using_memory = True
            logger.info("elasticsearch_memory_fallback_enabled", url=url)

    def ping(self) -> bool:
        """Return True if backend is available."""
        if self._client is not None:
            try:
                return bool(self._client.ping())
            except Exception:
                return False
        return True

    def index_event(self, index: str, doc_id: str, document: dict[str, Any]) -> None:
        """Persist a telemetry document under its canonical event_id."""
        if self._client is not None:
            self._client.index(index=index, id=doc_id, document=document)
            return
        self._memory_indices.setdefault(index, {})[doc_id] = dict(document)

    def search_events(
        self,
        index: str,
        *,
        source_type: str | None = None,
        source_entity: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query indexed telemetry events by common filter fields."""
        if self._client is not None:
            must: list[dict[str, Any]] = []
            if source_type:
                must.append({"term": {"source_type.keyword": source_type}})
            if source_entity:
                must.append({"term": {"source_entity.keyword": source_entity}})
            query: dict[str, Any] = {"bool": {"must": must}} if must else {"match_all": {}}
            resp = self._client.search(index=index, query=query, size=limit)
            return [hit["_source"] for hit in resp["hits"]["hits"]]

        docs = list(self._memory_indices.get(index, {}).values())
        if source_type:
            docs = [d for d in docs if d.get("source_type") == source_type]
        if source_entity:
            docs = [d for d in docs if d.get("source_entity") == source_entity]
        return docs[:limit]

    def count(self, index: str) -> int:
        """Count documents stored in an index."""
        if self._client is not None:
            return int(self._client.count(index=index)["count"])
        return len(self._memory_indices.get(index, {}))
