"""Evaluate Mondrian Split-Conformal Abstention on Real Phase 31 Saved Predictions (.npz).

Compares two honest calibration regimes over the exact same saved Phase 31 prediction files:
  1. `exchangeable_in_domain_control` — 50% calibration / 50% eval split within Target Oracle (verifies
     finite-sample bound P(miscoverage) <= alpha holds when exchangeability is satisfied!).
  2. `cross_domain_shift_audit` — 10% labeled calibration pilot vs 90% held-out eval on cross-dataset
     models (`hgb_source_only`, `coral_hgb`, `dann_grl_nn`, `di_nids_dann_osvm`), transparently showing
     when abstention (`INVESTIGATION_REQUIRED`) absorbs uncertainty instead of emitting false alerts!
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from backend.detection.calibration.conformal import SplitConformalGate
from research.phase31.data_audit.population_accounting import CANONICAL_DIRECTIONS
from research.phase31.experiments.artifact_store import PredictionArtifactStore


def run_conformal_evaluation(
    *,
    out_path: Path = Path("research/phase31/outputs/statistics/phase31_conformal_evaluation.json"),
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    store = PredictionArtifactStore()
    rng = np.random.default_rng(seed)
    results: list[dict[str, Any]] = []

    methods = [
        "hgb_source_only",
        "coral_hgb",
        "dann_grl_nn",
        "di_nids_dann_osvm",
        "target_supervised_oracle_hgb",
    ]
    for src, tgt in CANONICAL_DIRECTIONS:
        pair = f"{src}_to_{tgt}"
        for m in methods:
            exp_id = f"unified_extension_{pair}_{m}"
            pred = store.load_predictions(exp_id)
            y = pred["y_true"]
            s = pred["scores"]

            # Disjoint calibration vs evaluation split (strictly non-overlapping indices)
            perm = rng.permutation(len(y))
            n_cal = max(200, int(0.10 * len(y))) if m != "target_supervised_oracle_hgb" else int(0.50 * len(y))
            cal_idx = perm[:n_cal]
            ev_idx = perm[n_cal:]
            if len(np.unique(y[cal_idx])) < 2:
                continue

            gate = SplitConformalGate(alpha_benign=alpha, alpha_attack=alpha).fit(s[cal_idx], y[cal_idx])
            metrics = gate.evaluate(s[ev_idx], y[ev_idx])
            results.append(
                {
                    "experiment_id": exp_id,
                    "pair": pair,
                    "method": m,
                    "regime": (
                        "exchangeable_in_domain_control"
                        if m == "target_supervised_oracle_hgb"
                        else "cross_domain_calibration_audit"
                    ),
                    "n_calibration": int(len(cal_idx)),
                    "n_evaluation": int(len(ev_idx)),
                    **metrics,
                }
            )

    payload = {
        "schema": "vigilia.phase31.conformal_evaluation.v1",
        "is_synthetic": False,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "alpha": alpha,
        "evaluations": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    rep = run_conformal_evaluation(alpha=0.05, seed=42)
    print(f"Saved Phase 31 conformal evaluation ({len(rep['evaluations'])} models).")
