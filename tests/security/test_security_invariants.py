"""Security & Safety Invariant tests (THREAT_MODEL.md INV-01 through INV-08 & RBAC)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api.schemas.telemetry import sanitize_untrusted_text
from backend.core.config import AutonomyMode, Settings
from backend.core.exceptions import SafetyInvariantError
from backend.governance.permissions.rbac import Role
from backend.governance.safety.guard import AssetTier, SafetyGuard
from backend.storage.redis.client import RedisStateStore


@pytest.mark.security
def test_inv01_factory_default_autonomy_is_minimum() -> None:
    default_cfg = Settings()
    assert default_cfg.vigilia_autonomy_mode == AutonomyMode.MINIMUM


@pytest.mark.security
def test_inv02_inv03_inv04_safety_guard_enforcement() -> None:
    redis_store = RedisStateStore(force_memory=True)
    guard = SafetyGuard(redis_store)

    # INV-02: Tier 0 and Tier 1 NEVER auto-contained without human approval
    for protected_tier in (AssetTier.TIER_0, AssetTier.TIER_1):
        with pytest.raises(SafetyInvariantError) as exc_info:
            guard.assert_containment_permitted(
                asset_tier=protected_tier,
                autonomy_mode=AutonomyMode.HIGH,
                human_approved=False,
                corroborating_signals=5,
            )
        assert exc_info.value.details["invariant"] == "INV-02"

    # INV-03: Single-signal containment rejected even on Tier 3 under HIGH mode
    with pytest.raises(SafetyInvariantError) as exc_sig:
        guard.assert_containment_permitted(
            asset_tier=AssetTier.TIER_3,
            autonomy_mode=AutonomyMode.HIGH,
            human_approved=False,
            corroborating_signals=1,
        )
    assert exc_sig.value.details["invariant"] == "INV-03"

    # Valid Tier 3 containment with multi-signal corroboration under HIGH mode succeeds
    guard.assert_containment_permitted(
        asset_tier=AssetTier.TIER_3,
        autonomy_mode=AutonomyMode.HIGH,
        human_approved=False,
        corroborating_signals=2,
    )

    # INV-04: Fail-closed when Redis safety state is unreachable
    redis_store.simulate_outage(True)
    assert guard.is_emergency_stop_active() is True
    with pytest.raises(SafetyInvariantError) as exc_estop:
        guard.assert_containment_permitted(
            asset_tier=AssetTier.TIER_3,
            autonomy_mode=AutonomyMode.HIGH,
            human_approved=True,
            corroborating_signals=5,
        )
    assert exc_estop.value.details["invariant"] == "INV-04"


@pytest.mark.security
def test_rbac_negative_access_controls(
    client: TestClient, role_headers: dict[Role, dict[str, str]]
) -> None:
    # Unauthenticated request denied
    assert client.get("/api/v1/assets").status_code == 401

    # VIEWER cannot create users, register assets, ingest telemetry, or trigger Emergency Stop
    viewer = role_headers[Role.VIEWER]
    assert (
        client.post(
            "/api/v1/assets",
            headers=viewer,
            json={
                "asset_id": "srv-1",
                "hostname": "srv1",
                "asset_type": "server",
                "asset_tier": "TIER_2",
            },
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/config/emergency-stop",
            headers=viewer,
            json={"active": True, "reason": "Viewer unauthorized attempt"},
        ).status_code
        == 403
    )

    # SOC_ANALYST CAN engage Emergency Stop, but CANNOT release it (SECURITY_ADMIN only)
    analyst = role_headers[Role.SOC_ANALYST]
    engage = client.post(
        "/api/v1/config/emergency-stop",
        headers=analyst,
        json={"active": True, "reason": "Suspected false-positive storm"},
    )
    assert engage.status_code == 200
    assert engage.json()["emergency_stop_active"] is True

    release_denied = client.post(
        "/api/v1/config/emergency-stop",
        headers=analyst,
        json={"active": False, "reason": "Analyst trying to release"},
    )
    assert release_denied.status_code == 403

    # SECURITY_ADMIN can release Emergency Stop
    release_ok = client.post(
        "/api/v1/config/emergency-stop",
        headers=role_headers[Role.SECURITY_ADMIN],
        json={"active": False, "reason": "Verified incident cleared"},
    )
    assert release_ok.status_code == 200
    assert release_ok.json()["emergency_stop_active"] is False


@pytest.mark.security
def test_inv08_untrusted_payload_sanitization() -> None:
    malicious_string = "evil.com\x00\x07\x1b[31m" + ("A" * 800)
    sanitized = sanitize_untrusted_text(malicious_string, max_len=128)
    assert "\x00" not in sanitized
    assert "\x07" not in sanitized
    assert "\x1b" not in sanitized
    assert len(sanitized) == 128
