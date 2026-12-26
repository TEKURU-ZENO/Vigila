"""Stage 31.5: Metrics, Calibration, Resampling & Finite-Sample P-Value Validator."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def validate_phase31_metrics(
    stats_path: Path = Path("research/phase31/outputs/statistics/phase31_validated_statistics.json"),
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not stats_path.exists():
        return False, [f"Missing statistical report: {stats_path}"]

    rep = json.loads(stats_path.read_text(encoding="utf-8"))
    if rep.get("recomputed_strictly_from_saved_predictions") is not True:
        errors.append("Statistical report was not recomputed from saved prediction artifacts")
    if rep.get("n_bootstrap_resamples", 0) < 1000:
        errors.append(f"Expected >= 1000 bootstrap resamples, got {rep.get('n_bootstrap_resamples')}")

    for _track, rows in rep.get("tracks", {}).items():
        for r in rows:
            m = r["metrics_validation_frozen_threshold"]
            for bounded_key in ("roc_auc", "pr_auc", "fpr", "recall", "precision", "ece", "brier_score"):
                val = float(m[bounded_key])
                if not (0.0 <= val <= 1.0):
                    errors.append(f"{r['experiment_id']}: {bounded_key}={val} out of [0,1]")
            if m["alerts_per_million_flows"] < 0 or m["false_alerts_per_million_benign_flows"] < 0:
                errors.append(f"{r['experiment_id']}: negative alert rate")
            boot = r["bootstrap_uncertainty"]
            for kind in ("stratified_95_ci", "block_95_ci"):
                lo, hi = boot[kind]["roc_auc"]
                if lo > hi + 1e-6:
                    errors.append(f"{r['experiment_id']}: inverted {kind} ROC-AUC CI [{lo}, {hi}]")

    for t in rep.get("paired_significance_tests", []):
        if float(t["p_value_two_sided"]) <= 0.0:
            errors.append(f"{t['model_a']}: literal 0.0 p_value_two_sided")
        if float(t["adjusted_p_value"]) <= 0.0:
            errors.append(f"{t['model_a']}: literal 0.0 adjusted_p_value")
        lo, hi = t["ci_95"]
        if lo > hi + 1e-6:
            errors.append(f"{t['model_a']}: inverted paired CI [{lo}, {hi}]")

    return len(errors) == 0, errors


if __name__ == "__main__":
    ok, errs = validate_phase31_metrics()
    if not ok:
        for e in errs:
            print(f"[FAIL:metrics] {e}")
        sys.exit(1)
    print("[PASS] Phase 31 Metrics, Calibration, Resampling Sensitivity & Finite P-Values.")
