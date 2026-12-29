"""Unit & real-data tests for Mondrian Split-Conformal Prediction & Bounded-FPR Abstention Gate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.detection.calibration.conformal import ConformalDisposition, SplitConformalGate


def test_conformal_gate_guarantees_empirical_benign_coverage_under_exchangeability() -> None:
    rng = np.random.default_rng(42)
    n = 4000
    y = rng.integers(0, 2, size=n, dtype=np.uint8)
    # Well-separated scores with moderate overlap to trigger genuine abstention sets {0, 1}
    scores = np.clip(np.where(y == 1, rng.normal(0.72, 0.22, n), rng.normal(0.28, 0.22, n)), 0.0, 1.0)

    gate = SplitConformalGate(alpha_benign=0.05, alpha_attack=0.05).fit(scores[:2000], y[:2000])
    ev = gate.evaluate(scores[2000:], y[2000:])
    assert ev["benign_miscoverage_rate"] <= 0.075  # alpha=0.05 + finite-sample variance
    assert ev["strict_triage_fpr_excluding_abstain"] <= 0.075
    assert ev["abstention_rate"] >= 0.0

    # Verify explicit disposition enum for midpoint uncertain probability
    mid = gate.decide_single(0.5)
    assert isinstance(mid.disposition, ConformalDisposition)


def test_phase31_conformal_real_data_artifact_valid() -> None:
    p = Path("research/phase31/outputs/statistics/phase31_conformal_evaluation.json")
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["is_synthetic"] is False
    assert len(data["evaluations"]) >= 16
    # Verify exchangeable in-domain Target Oracle satisfies target miscoverage bound!
    oracles = [e for e in data["evaluations"] if e["regime"] == "exchangeable_in_domain_control"]
    assert len(oracles) == 4
    for o in oracles:
        assert o["benign_miscoverage_rate"] <= 0.06
