"""RBAC permission model, Argon2 password hashing, and PyJWT token utilities."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from backend.core.config import Settings
from backend.core.exceptions import AuthenticationError, AuthorizationError

_password_hasher = PasswordHasher()


class Role(StrEnum):
    """Canonical VIGILIA RBAC roles (SYSTEM_REQUIREMENTS.md Section 8)."""

    VIEWER = "VIEWER"
    SOC_ANALYST = "SOC_ANALYST"
    INCIDENT_COMMANDER = "INCIDENT_COMMANDER"
    ML_ENGINEER = "ML_ENGINEER"
    SECURITY_ADMIN = "SECURITY_ADMIN"


class Permission(StrEnum):
    """Granular permissions enforced across all API routes."""

    VIEW_TELEMETRY = "view:telemetry"
    INGEST_TELEMETRY = "ingest:telemetry"
    MANAGE_ASSETS = "manage:assets"
    VIEW_ASSETS = "view:assets"
    MANAGE_INCIDENTS = "manage:incidents"
    APPROVE_CONTAINMENT_LOW = "approve:containment:low"
    APPROVE_CONTAINMENT_HIGH = "approve:containment:high"
    TRIGGER_EMERGENCY_STOP = "trigger:emergency_stop"
    MANAGE_POLICIES = "manage:policies"
    REGISTER_MODELS = "register:models"
    PROMOTE_MODELS = "promote:models"
    VIEW_AUDIT = "view:audit"
    MANAGE_USERS = "manage:users"
    MANAGE_NOTIFICATIONS = "manage:notifications"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.VIEWER: frozenset(
        {
            Permission.VIEW_TELEMETRY,
            Permission.VIEW_ASSETS,
            Permission.VIEW_AUDIT,
        }
    ),
    Role.SOC_ANALYST: frozenset(
        {
            Permission.VIEW_TELEMETRY,
            Permission.INGEST_TELEMETRY,
            Permission.VIEW_ASSETS,
            Permission.MANAGE_INCIDENTS,
            Permission.APPROVE_CONTAINMENT_LOW,
            Permission.TRIGGER_EMERGENCY_STOP,
            Permission.VIEW_AUDIT,
            Permission.MANAGE_NOTIFICATIONS,
        }
    ),
    Role.INCIDENT_COMMANDER: frozenset(
        {
            Permission.VIEW_TELEMETRY,
            Permission.INGEST_TELEMETRY,
            Permission.VIEW_ASSETS,
            Permission.MANAGE_ASSETS,
            Permission.MANAGE_INCIDENTS,
            Permission.APPROVE_CONTAINMENT_LOW,
            Permission.APPROVE_CONTAINMENT_HIGH,
            Permission.TRIGGER_EMERGENCY_STOP,
            Permission.VIEW_AUDIT,
            Permission.MANAGE_NOTIFICATIONS,
        }
    ),
    Role.ML_ENGINEER: frozenset(
        {
            Permission.VIEW_TELEMETRY,
            Permission.INGEST_TELEMETRY,
            Permission.VIEW_ASSETS,
            Permission.REGISTER_MODELS,
            Permission.VIEW_AUDIT,
        }
    ),
    Role.SECURITY_ADMIN: frozenset(Permission),
}


@dataclass(frozen=True, slots=True)
class AuthenticatedPrincipal:
    """Verified caller identity extracted from a signed JWT."""

    username: str
    role: Role
    user_id: int

    def has_permission(self, permission: Permission) -> bool:
        return permission in ROLE_PERMISSIONS[self.role]

    def require_permission(self, permission: Permission) -> None:
        if not self.has_permission(permission):
            raise AuthorizationError(
                f"Role '{self.role.value}' lacks required permission '{permission.value}'.",
                details={"role": self.role.value, "required_permission": permission.value},
            )


def hash_password(plain_password: str) -> str:
    """Hash a password using Argon2id."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2 hash."""
    try:
        return _password_hasher.verify(password_hash, plain_password)
    except VerifyMismatchError:
        return False


def create_access_token(
    *,
    user_id: int,
    username: str,
    role: Role,
    settings: Settings,
) -> str:
    """Mint a signed JWT access token."""
    now = datetime.now(UTC)
    payload = {
        "sub": username,
        "uid": user_id,
        "role": role.value,
        "iat": int(now.timestamp()),
        "exp": int(
            (now + timedelta(minutes=settings.vigilia_access_token_expire_minutes)).timestamp()
        ),
    }
    return jwt.encode(
        payload,
        settings.vigilia_jwt_secret_key,
        algorithm=settings.vigilia_jwt_algorithm,
    )


def decode_access_token(token: str, settings: Settings) -> AuthenticatedPrincipal:
    """Decode and validate a signed JWT into an AuthenticatedPrincipal."""
    try:
        payload = jwt.decode(
            token,
            settings.vigilia_jwt_secret_key,
            algorithms=[settings.vigilia_jwt_algorithm],
        )
        return AuthenticatedPrincipal(
            user_id=int(payload["uid"]),
            username=str(payload["sub"]),
            role=Role(str(payload["role"])),
        )
    except (jwt.PyJWTError, KeyError, ValueError) as exc:
        raise AuthenticationError(f"Invalid or expired authentication token: {exc}") from exc
