"""Identity Service routes: login, RBAC user creation, and caller profile."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import (
    get_app_settings,
    get_current_principal,
    get_db_session,
    require_permission,
)
from backend.api.schemas.platform import (
    LoginRequest,
    TokenResponse,
    UserCreateRequest,
    UserResponse,
)
from backend.core.config import Settings
from backend.core.exceptions import AuthenticationError, ConflictError
from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import (
    AuthenticatedPrincipal,
    Permission,
    Role,
    create_access_token,
    hash_password,
    verify_password,
)
from backend.storage.postgres.models import UserModel

router = APIRouter(prefix="/auth", tags=["identity"])


@router.post("/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    """Authenticate username/password and mint a signed JWT."""
    user = db.execute(
        select(UserModel).where(UserModel.username == payload.username)
    ).scalar_one_or_none()
    if (
        user is None
        or not user.is_active
        or not verify_password(payload.password, user.password_hash)
    ):
        AuditService.record(
            db,
            actor=payload.username,
            actor_role="ANONYMOUS",
            action="auth.login",
            resource_type="user",
            resource_id=payload.username,
            outcome="DENIED",
        )
        raise AuthenticationError("Invalid username or password.")

    role = Role(user.role)
    token = create_access_token(
        user_id=user.id,
        username=user.username,
        role=role,
        settings=settings,
    )
    AuditService.record(
        db,
        actor=user.username,
        actor_role=role.value,
        action="auth.login",
        resource_type="user",
        resource_id=str(user.id),
        outcome="SUCCESS",
    )
    return TokenResponse(access_token=token, role=role, username=user.username)


@router.post("/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: UserCreateRequest,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_USERS)),
    db: Session = Depends(get_db_session),
) -> UserModel:
    """Create a new RBAC user (SECURITY_ADMIN only)."""
    existing = db.execute(
        select(UserModel).where(
            (UserModel.username == payload.username) | (UserModel.email == payload.email)
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise ConflictError(f"User '{payload.username}' or email '{payload.email}' already exists.")

    user = UserModel(
        username=payload.username,
        email=payload.email,
        password_hash=hash_password(payload.password),
        role=payload.role.value,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="identity.user_created",
        resource_type="user",
        resource_id=user.username,
        details={"role": user.role},
    )
    return user


@router.get("/me", response_model=UserResponse)
def get_me(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    db: Session = Depends(get_db_session),
) -> UserModel:
    """Return the authenticated caller's profile."""
    user = db.execute(
        select(UserModel).where(UserModel.id == principal.user_id)
    ).scalar_one_or_none()
    if user is None:
        raise AuthenticationError("Authenticated user no longer exists.")
    return user
