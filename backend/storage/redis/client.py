"""Redis client wrapper with deterministic in-memory TTL fallback for local tests."""

from __future__ import annotations

import time
from typing import Any

from backend.core.logging import get_logger

logger = get_logger(__name__)


class RedisStateStore:
    """Real-time key-value store supporting live Redis or local in-memory TTL fallback."""

    def __init__(
        self,
        *,
        host: str = "localhost",
        port: int = 6379,
        password: str | None = None,
        use_memory_fallback: bool = True,
        force_memory: bool = False,
    ) -> None:
        self._memory: dict[str, tuple[str, float | None]] = {}
        self._client: Any = None
        self.using_memory = False
        self._reachable = True

        if force_memory:
            self.using_memory = True
            return

        try:
            import redis

            client = redis.Redis(
                host=host,
                port=port,
                password=password or None,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
            client.ping()
            self._client = client
        except Exception as exc:
            if not use_memory_fallback:
                self._reachable = False
                raise RuntimeError(f"Redis unreachable at {host}:{port}: {exc}") from exc
            self.using_memory = True
            logger.info("redis_memory_fallback_enabled", host=host, port=port)

    def _evict_expired(self, key: str) -> None:
        item = self._memory.get(key)
        if item is not None and item[1] is not None and time.monotonic() >= item[1]:
            self._memory.pop(key, None)

    def ping(self) -> bool:
        """Check store availability."""
        if not self._reachable:
            return False
        if self._client is not None:
            try:
                return bool(self._client.ping())
            except Exception:
                return False
        return True

    def get(self, key: str) -> str | None:
        """Fetch string value for key."""
        if not self._reachable:
            raise ConnectionError("Redis state store unavailable")
        if self._client is not None:
            val = self._client.get(key)
            return str(val) if val is not None else None
        self._evict_expired(key)
        item = self._memory.get(key)
        return item[0] if item is not None else None

    def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None:
        """Store string value with optional TTL."""
        if not self._reachable:
            raise ConnectionError("Redis state store unavailable")
        if self._client is not None:
            self._client.set(key, value, ex=ttl_seconds)
            return
        expires_at = (time.monotonic() + ttl_seconds) if ttl_seconds is not None else None
        self._memory[key] = (value, expires_at)

    def set_if_absent(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        """Atomically set key only if absent (used for sliding-window deduplication)."""
        if not self._reachable:
            raise ConnectionError("Redis state store unavailable")
        if self._client is not None:
            return bool(self._client.set(key, value, nx=True, ex=ttl_seconds))
        self._evict_expired(key)
        if key in self._memory:
            return False
        self._memory[key] = (value, time.monotonic() + ttl_seconds)
        return True

    def delete(self, key: str) -> None:
        """Delete key."""
        if self._client is not None:
            self._client.delete(key)
            return
        self._memory.pop(key, None)

    def simulate_outage(self, unavailable: bool) -> None:
        """Test helper for fail-closed safety invariant verification (INV-04)."""
        self._reachable = not unavailable
