"""Phase 16-17 Tests: Level 2 Stochastic Digital Twin, Independent Safety Shield, & Synthetic RL Provenance."""

from __future__ import annotations

import json
from pathlib import Path

from backend.governance.safety.guard import AssetTier
from backend.simulation.environment.gym_env import DefenseAction
from backend.simulation.stochastic_twin.env_v2 import (
    IndependentSafetyShield,
    StochasticCyberTwinEnv,
    StochasticScenario,
)


def test_independent_safety_shield_blocks_tier01_and_low_telemetry_isolation() -> None:
    shield = IndependentSafetyShield(max_isolation_uncertainty=0.65)

    # Tier 0 isolation without approval MUST be overridden to ESCALATE_HUMAN_APPROVAL
    act, shielded, reason = shield.filter_action(
        DefenseAction.RECOMMEND_ISOLATE_ENDPOINT,
        focal_tier=AssetTier.TIER_0,
        human_approved_tier01=False,
        epistemic_uncertainty=0.20,
        telemetry_available=True,
    )
    assert shielded is True
    assert act == DefenseAction.ESCALATE_HUMAN_APPROVAL
    assert reason is not None and "INV-02" in reason

    # Tier 2 isolation during telemetry dropout MUST be overridden to REQUEST_EVIDENCE
    act2, shielded2, reason2 = shield.filter_action(
        DefenseAction.RECOMMEND_ISOLATE_ENDPOINT,
        focal_tier=AssetTier.TIER_2,
        human_approved_tier01=False,
        epistemic_uncertainty=0.30,
        telemetry_available=False,
    )
    assert shielded2 is True
    assert act2 == DefenseAction.REQUEST_EVIDENCE
    assert reason2 is not None and "EPISTEMIC-SHIELD" in reason2


def test_stochastic_twin_zero_policy_violations_under_sensor_outage() -> None:
    env = StochasticCyberTwinEnv(
        topology_name="unseen_finance_16",
        scenario=StochasticScenario.SENSOR_OUTAGE_DEGRADED,
        use_safety_shield=True,
        seed=101,
    )
    obs, _ = env.reset(seed=101)
    assert obs.shape == (StochasticCyberTwinEnv.OBSERVATION_DIM,)
    done = False
    while not done:
        # Deliberately try aggressive isolation every step; shield MUST maintain 0 policy violations!
        obs, _, term, trunc, info = env.step(int(DefenseAction.RECOMMEND_ISOLATE_ENDPOINT))
        assert info["policy_violations"] == 0
        done = term or trunc
    assert env.policy_violations == 0
    assert 0.0 <= env.mean_service_availability <= 1.0


def test_phase9_and_phase17_rl_artifacts_carry_mandatory_synthetic_provenance() -> None:
    for rel_path in (
        "research/reports/phase9_rl_benchmark.json",
        "research/reports/phase17_safe_rl_v2_benchmark.json",
    ):
        p = Path(rel_path)
        assert p.exists(), f"Missing {rel_path}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["is_synthetic"] is True
        assert data["environment_type"]
        assert data["environment_version"]
        assert len(data["limitations"]) >= 2

    p17 = json.loads(Path("research/reports/phase17_safe_rl_v2_benchmark.json").read_text(encoding="utf-8"))
    assert len(p17["training_seeds"]) >= 3
    assert len(p17["evaluation_seeds"]) >= 5
    assert all(row["total_policy_violations"] == 0 for row in p17["unseen_topologies"])
    assert len(p17["pareto_frontier_unseen"]) >= 1
