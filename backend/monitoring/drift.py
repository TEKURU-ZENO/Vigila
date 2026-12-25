"""Phase 5: Population Stability Index (PSI), KS-test drift monitor, and retraining/rollback triggers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import ks_2samp


@dataclass(slots=True)
class FeatureDriftResult:
    """Drift diagnostics for a single numeric feature."""

    feature: str
    psi: float
    ks_statistic: float
    ks_p_value: float
    drifted: bool


@dataclass(slots=True)
class DriftReport:
    """Aggregated model/data drift evaluation with retraining & rollback recommendations."""

    overall_drift_detected: bool
    drifted_feature_count: int
    total_features: int
    mean_psi: float
    max_psi: float
    prediction_entropy_shift: float | None = None
    recommended_action: str = "KEEP_CURRENT_MODEL"
    feature_results: list[FeatureDriftResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_drift_detected": self.overall_drift_detected,
            "drifted_feature_count": self.drifted_feature_count,
            "total_features": self.total_features,
            "mean_psi": round(self.mean_psi, 5),
            "max_psi": round(self.max_psi, 5),
            "prediction_entropy_shift": (
                round(self.prediction_entropy_shift, 5) if self.prediction_entropy_shift is not None else None
            ),
            "recommended_action": self.recommended_action,
            "drifted_features": [r.feature for r in self.feature_results if r.drifted],
        }


def compute_psi(reference: np.ndarray, current: np.ndarray, *, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI >= 0.25 indicates significant distribution shift)."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_hist / max(float(np.sum(ref_hist)), 1.0), eps, 1.0)
    cur_pct = np.clip(cur_hist / max(float(np.sum(cur_hist)), 1.0), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


class DriftMonitor:
    """Monitors feature and prediction drift to govern offline candidate retraining & rollback (R5)."""

    def __init__(
        self,
        *,
        feature_names: list[str],
        reference_x: np.ndarray,
        reference_entropies: np.ndarray | None = None,
        psi_threshold: float = 0.25,
        ks_alpha: float = 0.01,
        drifted_ratio_trigger: float = 0.25,
    ) -> None:
        self.feature_names = list(feature_names)
        self.reference_x = np.asarray(reference_x, dtype=np.float64)
        self.reference_mean_entropy = float(np.mean(reference_entropies)) if reference_entropies is not None else None
        self.psi_threshold = psi_threshold
        self.ks_alpha = ks_alpha
        self.drifted_ratio_trigger = drifted_ratio_trigger

    def evaluate(
        self,
        current_x: np.ndarray,
        *,
        current_entropies: np.ndarray | None = None,
    ) -> DriftReport:
        cur = np.asarray(current_x, dtype=np.float64)
        results: list[FeatureDriftResult] = []

        for idx, name in enumerate(self.feature_names):
            ref_col = self.reference_x[:, idx]
            cur_col = cur[:, idx]
            psi_val = compute_psi(ref_col, cur_col)
            ks_res = ks_2samp(ref_col, cur_col)
            ks_stat = float(ks_res.statistic)
            ks_p = float(ks_res.pvalue)
            drifted = psi_val >= self.psi_threshold or (ks_p < self.ks_alpha and ks_stat >= 0.15)
            results.append(
                FeatureDriftResult(
                    feature=name,
                    psi=psi_val,
                    ks_statistic=ks_stat,
                    ks_p_value=ks_p,
                    drifted=drifted,
                )
            )

        psis = [r.psi for r in results] or [0.0]
        drifted_count = sum(1 for r in results if r.drifted)
        ratio = drifted_count / max(len(results), 1)

        ent_shift: float | None = None
        if current_entropies is not None and self.reference_mean_entropy is not None:
            ent_shift = float(np.mean(current_entropies)) - self.reference_mean_entropy

        overall = ratio >= self.drifted_ratio_trigger or (ent_shift is not None and ent_shift >= 0.15)
        if ratio >= 0.50:
            action = "CANDIDATE_RETRAIN_AND_EVALUATE_ROLLBACK"
        elif overall:
            action = "COLLECT_VERIFIED_LABELS_AND_SCHEDULE_OFFLINE_RETRAIN"
        else:
            action = "KEEP_CURRENT_MODEL"

        return DriftReport(
            overall_drift_detected=overall,
            drifted_feature_count=drifted_count,
            total_features=len(results),
            mean_psi=float(np.mean(psis)),
            max_psi=float(np.max(psis)),
            prediction_entropy_shift=ent_shift,
            recommended_action=action,
            feature_results=results,
        )
