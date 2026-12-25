"""Shared pytest fixtures for VIGILIA API, RBAC, and isolated database tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.core.config import AutonomyMode, Settings
from backend.governance.permissions.rbac import Role


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated per-test Settings backed by a temporary SQLite database."""
    db_file = tmp_path / "vigilia_test.db"
    return Settings(
        vigilia_env="test",
        vigilia_log_level="WARNING",
        database_url=f"sqlite:///{db_file.as_posix()}",
        vigilia_jwt_secret_key="test-secret-key-for-vigilia-unit-tests-only-64bytes",
        vigilia_autonomy_mode=AutonomyMode.MINIMUM,
        redis_use_memory_fallback=True,
        redis_force_memory=True,
        elasticsearch_use_memory_fallback=True,
        bootstrap_admin_username="admin",
        bootstrap_admin_password="AdminPassword!123",
    )


@pytest.fixture()
def client(test_settings: Settings) -> Iterator[TestClient]:
    """Yield a FastAPI TestClient with lifespan started and isolated state."""
    app = create_app(settings=test_settings)
    with TestClient(app) as test_client:
        yield test_client


def login_token(client: TestClient, username: str, password: str) -> str:
    """Authenticate against /api/v1/auth/login and return Bearer token."""
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )
    assert resp.status_code == 200, resp.text
    return str(resp.json()["access_token"])


@pytest.fixture()
def admin_headers(client: TestClient) -> dict[str, str]:
    token = login_token(client, "admin", "AdminPassword!123")
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def role_headers(client: TestClient, admin_headers: dict[str, str]) -> dict[Role, dict[str, str]]:
    """Create one user per RBAC role and return their Authorization headers."""
    headers: dict[Role, dict[str, str]] = {Role.SECURITY_ADMIN: admin_headers}
    for role in (
        Role.VIEWER,
        Role.SOC_ANALYST,
        Role.INCIDENT_COMMANDER,
        Role.ML_ENGINEER,
    ):
        uname = f"user_{role.value.lower()}"
        pwd = "RolePassword!123"
        resp = client.post(
            "/api/v1/auth/users",
            headers=admin_headers,
            json={
                "username": uname,
                "email": f"{uname}@vigilia.local",
                "password": pwd,
                "role": role.value,
            },
        )
        assert resp.status_code == 201, resp.text
        tok = login_token(client, uname, pwd)
        headers[role] = {"Authorization": f"Bearer {tok}"}
    return headers
