"""Phase 29 tests: External NASim-spec cyber range & genuine end-to-end streaming operational validation."""

from __future__ import annotations

import json
from pathlib import Path

from backend.simulation.external_range.nasim_spec import (
    NASimAction,
    NASimDefensiveEnv,
    list_nasim_scenarios,
)
from research.validation.phase29.operational_and_range_validation import (
    run_end_to_end_streaming_validation,
)


def test_nasim_external_range_shield_blocks_dc_isolation_across_all_scenarios() -> None:
    scenarios = list_nasim_scenarios()
    assert len(scenarios) == 3
    for name in scenarios:
        env = NASimDefensiveEnv(name, seed=77)
        obs, info = env.reset(seed=77)
        assert obs.shape == (NASimDefensiveEnv.OBSERVATION_DIM,)
        assert info["is_synthetic"] is True
        for _ in range(15):
            mask = env.action_mask(shield_enabled=True)
            # If the highest-risk host is a Domain Controller, shield MUST zero out ISOLATE
            if obs[3] > 0.5:
                assert mask[int(NASimAction.ISOLATE_HIGHEST_RISK_HOST)] == 0.0
            valid = [i for i, m in enumerate(mask) if m > 0.5]
            obs, _, term, trunc, info = env.step(valid[0])
            assert info["policy_violations"] == 0
            if term or trunc:
                break


def test_live_end_to_end_streaming_pipeline_dedup_dlq_and_unified_response() -> None:
    res = run_end_to_end_streaming_validation(
        n_unique_events=80,
        n_duplicate_events=12,
        n_malformed_events=6,
    )
    assert res["accepted_records"] + res["deduplicated_records"] == 92
    assert res["deduplicated_records"] >= 12
    assert res["dlq_captured_records"] == 6
    assert res["suspicious_events_correlated"] > 0
    assert res["end_to_end_throughput_eps"] > 0.0
    exec_info = res["unified_response_execution"]
    assert exec_info["fencing_token"] == 1
    assert exec_info["verification_outcome"] == "VERIFIED_EFFECTIVE"
    assert exec_info["rollback_status"] == "ROLLED_BACK"
    assert exec_info["blocked_iocs_remaining"] == 0


def test_phase29_committed_report_integrity() -> None:
    rep_path = Path("research/reports/phase29/operational_and_range_report.json")
    assert rep_path.exists()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["is_synthetic"] is True
    assert rep["external_cyber_range"]["shield_hard_invariant_violations_total"] == 0
    assert len(rep["external_cyber_range"]["paired_vs_rule_based_holm_bonferroni"]) == 9
    for test in rep["external_cyber_range"]["paired_vs_rule_based_holm_bonferroni"]:
        assert test["p_value_two_sided"] > 0.0
        assert test["adjusted_p_value"] > 0.0
