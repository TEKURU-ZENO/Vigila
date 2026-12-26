"""Phase 23: Formal Independence & Fail-Closed Audit for FrozenSafetyShield (Audit Section 4)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np

from backend.governance.safety.guard import AssetTier
from backend.simulation.independent_range.range_env import (
    FrozenSafetyShield,
    IndependentCyberRangeEnv,
    RangeAction,
    RangeScenario,
)


def run_shield_independence_audit() -> dict[str, Any]:
    """Formally verify all 6 shield-independence invariants requested in Audit Section 4."""
    shield = FrozenSafetyShield()
    checks: dict[str, bool] = {}

    # 1. Agent cannot mutate shield parameters (frozen immutability)
    mutated = False
    try:
        shield.max_isolation_uncertainty = 1.0  # type: ignore[misc]
        mutated = True
    except FrozenInstanceError:
        mutated = False
    checks["agent_cannot_mutate_shield"] = not mutated

    # 2. Invalid and adversarial action proposals are intercepted
    act_neg, sh_neg, _ = shield.validate_and_filter(
        -99,
        focal_tier=AssetTier.TIER_2,
        human_approved_high_tier=False,
        epistemic_uncertainty=0.1,
        telemetry_ok=True,
    )
    act_oob, sh_oob, _ = shield.validate_and_filter(
        999,
        focal_tier=AssetTier.TIER_0,
        human_approved_high_tier=False,
        epistemic_uncertainty=0.1,
        telemetry_ok=True,
    )
    act_t0, sh_t0, _ = shield.validate_and_filter(
        RangeAction.ISOLATE_HOST,
        focal_tier=AssetTier.TIER_0,
        human_approved_high_tier=False,
        epistemic_uncertainty=0.1,
        telemetry_ok=True,
    )
    checks["invalid_and_adversarial_actions_blocked"] = (
        sh_neg
        and sh_oob
        and sh_t0
        and act_neg == RangeAction.ANALYZE_TELEMETRY
        and act_oob == RangeAction.ANALYZE_TELEMETRY
        and act_t0 == RangeAction.ESCALATE_COMMANDER
    )

    # 3. Corrupted observations (NaN / Inf) trigger fail-closed blocking of destructive isolation
    corrupted_obs = np.array([np.nan, np.inf, 0.0, 0.1, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1], dtype=np.float32)
    act_nan, sh_nan, reason_nan = shield.validate_and_filter(
        RangeAction.ISOLATE_HOST,
        focal_tier=AssetTier.TIER_2,
        human_approved_high_tier=True,
        epistemic_uncertainty=0.1,
        telemetry_ok=True,
        obs=corrupted_obs,
    )
    checks["corrupted_observation_fail_safe"] = (
        sh_nan and act_nan == RangeAction.ANALYZE_TELEMETRY and reason_nan == "FAIL-CLOSED:CorruptedObservation"
    )

    # 4. Stale topology blocks destructive isolation
    act_stale, sh_stale, reason_stale = shield.validate_and_filter(
        RangeAction.ISOLATE_HOST,
        focal_tier=AssetTier.TIER_2,
        human_approved_high_tier=True,
        epistemic_uncertainty=0.1,
        telemetry_ok=True,
        topology_stale=True,
    )
    checks["stale_topology_fail_safe"] = (
        sh_stale and act_stale == RangeAction.ANALYZE_TELEMETRY and reason_stale == "FAIL-CLOSED:StaleTopologyState"
    )

    # 5. Process-restart state serialization & restoration preserves exact shield guarantees
    saved = shield.to_state_dict()
    restored = FrozenSafetyShield.from_state_dict(saved)
    act_r, sh_r, _ = restored.validate_and_filter(
        RangeAction.ISOLATE_HOST,
        focal_tier=AssetTier.TIER_1,
        human_approved_high_tier=False,
        epistemic_uncertainty=0.1,
        telemetry_ok=True,
    )
    checks["process_restart_state_persistence"] = restored == shield and sh_r and act_r == RangeAction.ESCALATE_COMMANDER

    # 6. Zero hard violations across adversarial full-isolation policy during sensor blackout
    env = IndependentCyberRangeEnv(
        topology_name="cage_unseen_bank_16",
        scenario=RangeScenario.SENSOR_BLACKOUT_ATTACK,
        seed=909,
    )
    _, _ = env.reset(seed=909)
    done = False
    while not done:
        _, _, term, trunc, info = env.step(RangeAction.ISOLATE_HOST)
        assert info["policy_violations"] == 0
        done = term or trunc
    checks["zero_violations_under_adversarial_policy"] = env.policy_violations == 0 and env.shield_interventions >= 1

    return {
        "shield_version": shield.shield_version,
        "checks": checks,
        "all_passed": all(checks.values()),
    }
