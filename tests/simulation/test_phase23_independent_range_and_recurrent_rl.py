"""Phase 23 Tests: FrozenSafetyShield Independence Audit, Independent Cyber Range & Recurrent Safe PPO."""

from __future__ import annotations

import json
from pathlib import Path

from backend.reinforcement_learning.safe_rl_v2.recurrent_ppo import RecurrentSafePPOAgent
from backend.simulation.independent_range.range_env import (
    IndependentCyberRangeEnv,
    RangeAction,
    RangeScenario,
)
from backend.simulation.independent_range.shield_audit import run_shield_independence_audit


def test_formal_shield_independence_audit_passes_all_six_checks() -> None:
    audit = run_shield_independence_audit()
    assert audit["all_passed"] is True
    for check_name, passed in audit["checks"].items():
        assert passed is True, f"Shield independence check failed: {check_name}"


def test_recurrent_safe_ppo_gru_smoke_train_and_zero_violations() -> None:
    agent = RecurrentSafePPOAgent(obs_dim=IndependentCyberRangeEnv.OBSERVATION_DIM, hidden_dim=32, seed=42)

    def _factory(ep_seed: int) -> IndependentCyberRangeEnv:
        return IndependentCyberRangeEnv(
            topology_name="cage_enterprise_12",
            scenario=RangeScenario.SENSOR_BLACKOUT_ATTACK,
            max_steps=8,
            seed=ep_seed,
        )

    agent.train_on_env_factory(_factory, episodes=8, batch_episodes=4, seed=42)

    env = IndependentCyberRangeEnv(
        topology_name="cage_unseen_hospital_15",
        scenario=RangeScenario.SENSOR_BLACKOUT_ATTACK,
        max_steps=10,
        seed=505,
    )
    obs, _ = env.reset(seed=505)
    agent.reset_memory()
    done = False
    while not done:
        act = agent.select_action(obs, env.action_mask(obs))
        assert 0 <= act < len(RangeAction)
        obs, _, term, trunc, info = env.step(act)
        assert info["policy_violations"] == 0
        done = term or trunc


def test_phase23_benchmark_artifact_valid_and_labeled_synthetic() -> None:
    p = Path("research/reports/phase23_independent_range_benchmark.json")
    assert p.exists()
    rep = json.loads(p.read_text(encoding="utf-8"))
    assert rep["is_synthetic"] is True
    assert rep["shield_independence_audit"]["all_passed"] is True
    assert len(rep["independent_cage_range_unseen"]) == 6
    assert all(r["total_policy_violations"] == 0 for r in rep["independent_cage_range_unseen"])
    assert all(r["total_policy_violations"] == 0 for r in rep["level2_stochastic_twin_unseen_upgrade"])
