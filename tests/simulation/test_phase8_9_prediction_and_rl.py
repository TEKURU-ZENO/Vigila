"""Phase 8 & Phase 9 tests: Predictive Intelligence, Cyber Digital Twin, Policy Shield, and Safe RL."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from backend.api.schemas.common import SourceType
from backend.api.schemas.telemetry import EventProvenance, VigiliaEvent
from backend.governance.safety.guard import AssetTier
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph
from backend.prediction.forecasting.progression import AttackProgressionForecaster
from backend.prediction.propagation.exposure import AssetExposureAnalyzer
from backend.reinforcement_learning.training.evaluator import run_rl_comparison_benchmark
from backend.simulation.environment.gym_env import CyberDefenseEnv, DefenseAction
from backend.simulation.network_twin.twin import AttackScenario


@pytest.mark.simulation
def test_phase8_exposure_progression_and_uncertainty_intervals() -> None:
    graph = TemporalCyberGraph()
    t0 = datetime(2026, 12, 26, 5, 0, 0, tzinfo=UTC)
    links = [
        ("wkstn-01", "app-srv-01"),
        ("app-srv-01", "prod-db-01"),
        ("prod-db-01", "dc-01"),
    ]
    for i, (src, dst) in enumerate(links):
        graph.ingest_event(
            VigiliaEvent(
                event_id=f"evt_pred_{i:03d}",
                timestamp=t0 + timedelta(seconds=i * 10),
                source_type=SourceType.NETWORK,
                event_type="connection",
                source_entity=src,
                destination_entity=dst,
                protocol="TCP",
                provenance=EventProvenance(collector="zeek", source_event_id=f"zp_{i}"),
            )
        )

    analyzer = AssetExposureAnalyzer()
    exposed = analyzer.analyze_exposure(
        graph,
        compromised_entities=["wkstn-01"],
        asset_tiers={
            "dc-01": AssetTier.TIER_0,
            "prod-db-01": AssetTier.TIER_1,
            "app-srv-01": AssetTier.TIER_2,
        },
        max_hops=3,
    )
    assert len(exposed) == 3
    by_id = {e.asset_id: e for e in exposed}
    assert by_id["endpoint:app-srv-01"].min_hops == 1
    assert by_id["endpoint:dc-01"].asset_tier == AssetTier.TIER_0
    assert by_id["endpoint:dc-01"].exposure_lower_ci <= by_id["endpoint:dc-01"].exposure_probability
    assert by_id["endpoint:dc-01"].exposure_probability <= by_id["endpoint:dc-01"].exposure_upper_ci

    forecaster = AttackProgressionForecaster().fit_historical_sequences(
        [
            ["PORTSCAN", "BRUTEFORCE", "LATERAL_MOVEMENT", "INFILTRATION"],
            ["PORTSCAN", "BRUTEFORCE", "BOTNET", "INFILTRATION"],
        ]
    )
    report = forecaster.forecast(["PORTSCAN", "BRUTEFORCE"], seed=42)
    assert report.current_stage == "CREDENTIAL_ACCESS"
    assert len(report.candidate_next_stages) == 3
    for cand in report.candidate_next_stages:
        assert cand.ci_90_low <= cand.probability <= cand.ci_90_high
    assert 0.0 < report.epistemic_uncertainty <= 1.0

    cal = forecaster.evaluate_forecast_calibration([0.8, 0.2, 0.7], [1, 0, 1])
    assert cal["brier_score"] < 0.1


@pytest.mark.simulation
def test_phase9_policy_shield_and_rl_benchmark_zero_violations() -> None:
    # Verify deterministic Policy Shield blocks Tier 0/1 auto-isolation
    env_shielded = CyberDefenseEnv(
        topology_name="enterprise_standard",
        scenario=AttackScenario.LATERAL_RANSOMWARE,
        apply_policy_shield=True,
        seed=42,
    )
    env_shielded.reset(seed=42)
    # Force Tier 0 asset to be focal highest-risk node
    for asset in env_shielded.twin.topology.assets.values():
        asset.compromise_level = 0
    env_shielded.twin.topology.assets["dc-01"].compromise_level = 3

    mask = env_shielded.action_mask()
    assert mask[DefenseAction.RECOMMEND_ISOLATE_ENDPOINT] == 0.0
    _, _, _, _, info = env_shielded.step(int(DefenseAction.RECOMMEND_ISOLATE_ENDPOINT))
    assert info["shielded"] is True
    assert info["action_executed"] == DefenseAction.ESCALATE_HUMAN_APPROVAL.name
    assert env_shielded.policy_violations == 0

    # Verify full 6-policy comparison across seen & unseen topologies with 0 policy violations
    results = run_rl_comparison_benchmark(train_episodes=18, eval_seeds=[42, 137])
    assert len(results["seen_topology"]) == 6
    assert len(results["unseen_topology"]) == 6
    for split_key in ("seen_topology", "unseen_topology"):
        for entry in results[split_key]:
            assert entry["policy_violations"] == 0
            assert 0.0 <= entry["containment_rate"] <= 1.0
