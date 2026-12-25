"""FastAPI dependency injection providers for DB sessions, runtime services, and RBAC."""

from __future__ import annotations

from collections.abc import Callable, Generator

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.core.exceptions import AuthenticationError
from backend.governance.permissions.rbac import (
    AuthenticatedPrincipal,
    Permission,
    decode_access_token,
)
from backend.governance.safety.guard import SafetyGuard
from backend.storage.elasticsearch.client import ElasticsearchEventStore
from backend.storage.postgres.database import DatabaseManager
from backend.storage.redis.client import RedisStateStore

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


def get_db_session(request: Request) -> Generator[Session, None, None]:
    db: DatabaseManager = request.app.state.db
    yield from db.get_session()


def get_redis_store(request: Request) -> RedisStateStore:
    return request.app.state.redis  # type: ignore[no-any-return]


def get_es_store(request: Request) -> ElasticsearchEventStore:
    return request.app.state.elasticsearch  # type: ignore[no-any-return]


def get_safety_guard(request: Request) -> SafetyGuard:
    return request.app.state.safety_guard  # type: ignore[no-any-return]


def get_current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_app_settings),
) -> AuthenticatedPrincipal:
    """Validate Bearer JWT and return AuthenticatedPrincipal."""
    if credentials is None or not credentials.credentials:
        raise AuthenticationError("Missing Bearer authentication token.")
    return decode_access_token(credentials.credentials, settings)


def require_permission(permission: Permission) -> Callable[..., AuthenticatedPrincipal]:
    """Build a FastAPI dependency enforcing a specific RBAC permission."""

    def _dependency(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> AuthenticatedPrincipal:
        principal.require_permission(permission)
        return principal

    return _dependency
