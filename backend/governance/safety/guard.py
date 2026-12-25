"""Deterministic safety invariant enforcement (THREAT_MODEL.md Section 6)."""

from __future__ import annotations

from enum import StrEnum

from backend.core.config import AutonomyMode
from backend.core.exceptions import SafetyInvariantError
from backend.core.metrics import EMERGENCY_STOP_ACTIVE
from backend.storage.redis.client import RedisStateStore

EMERGENCY_STOP_KEY = "vigilia:safety:emergency_stop"


class AssetTier(StrEnum):
    """Critical asset tiers (SYSTEM_REQUIREMENTS.md Section 6)."""

    TIER_0 = "TIER_0"
    TIER_1 = "TIER_1"
    TIER_2 = "TIER_2"
    TIER_3 = "TIER_3"


class SafetyGuard:
    """Hard-coded deterministic safety shield independent of ML/LLM components."""

    def __init__(
        self, redis_store: RedisStateStore, *, default_emergency_stop: bool = False
    ) -> None:
        self._redis = redis_store
        if default_emergency_stop:
            self.set_emergency_stop(True)
        else:
            EMERGENCY_STOP_ACTIVE.set(0)

    def is_emergency_stop_active(self) -> bool:
        """Check Emergency Stop state; MUST FAIL CLOSED if Redis is unreachable (INV-04)."""
        try:
            raw = self._redis.get(EMERGENCY_STOP_KEY)
            active = raw == "1"
            EMERGENCY_STOP_ACTIVE.set(1 if active else 0)
            return active
        except Exception:
            # INV-04: Fail-closed — treat unreachable safety state as active Emergency Stop.
            EMERGENCY_STOP_ACTIVE.set(1)
            return True

    def set_emergency_stop(self, active: bool) -> None:
        """Engage or release global Emergency Stop."""
        self._redis.set(EMERGENCY_STOP_KEY, "1" if active else "0")
        EMERGENCY_STOP_ACTIVE.set(1 if active else 0)

    def assert_containment_permitted(
        self,
        *,
        asset_tier: AssetTier,
        autonomy_mode: AutonomyMode,
        human_approved: bool,
        corroborating_signals: int,
    ) -> None:
        """Enforce INV-02, INV-03, INV-04 before any containment execution."""
        # INV-04: Global Emergency Stop
        if self.is_emergency_stop_active():
            raise SafetyInvariantError(
                "Emergency Stop is active (or state unavailable); all automated actions halted.",
                details={"invariant": "INV-04"},
            )

        # INV-02: Tier 0 and Tier 1 NEVER auto-contained without explicit human approval
        if asset_tier in {AssetTier.TIER_0, AssetTier.TIER_1} and not human_approved:
            raise SafetyInvariantError(
                f"Automatic containment on {asset_tier.value} assets is prohibited without human approval.",
                details={"invariant": "INV-02", "asset_tier": asset_tier.value},
            )

        # INV-01 / Autonomy Mode boundary: MINIMUM & BALANCED require approval for containment
        if autonomy_mode in {AutonomyMode.MINIMUM, AutonomyMode.BALANCED} and not human_approved:
            raise SafetyInvariantError(
                f"Autonomy mode '{autonomy_mode.value}' requires human approval for containment.",
                details={"invariant": "INV-01", "autonomy_mode": autonomy_mode.value},
            )

        # INV-03: No single-signal containment
        if corroborating_signals < 2 and not human_approved:
            raise SafetyInvariantError(
                "Automated containment requires at least 2 corroborating signals.",
                details={"invariant": "INV-03", "corroborating_signals": corroborating_signals},
            )
