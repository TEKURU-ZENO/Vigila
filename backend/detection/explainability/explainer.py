"""Explainable AI: local feature attribution (SHAP-compatible) and deletion/insertion faithfulness (R4)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from backend.api.schemas.detection import DetectionExplanation, FeatureContribution


@dataclass(frozen=True, slots=True)
class FaithfulnessReport:
    """Automated faithfulness metrics verifying whether top attributed features drive model score."""

    deletion_auc: float
    insertion_auc: float
    score_drop_top3: float


class LocalFeatureExplainer:
    """Computes model-agnostic local feature attributions relative to a benign reference baseline."""

    def __init__(self, *, feature_names: list[str], reference_baseline: np.ndarray) -> None:
        self.feature_names = list(feature_names)
        ref = np.asarray(reference_baseline, dtype=np.float64)
        self.baseline_vector = np.median(ref, axis=0) if ref.ndim == 2 else ref

    def explain_instance(
        self,
        x_row: np.ndarray,
        score_fn: Callable[[np.ndarray], np.ndarray],
        *,
        top_k: int = 5,
        known_limitations: str = (
            "Local perturbation attribution reflects feature sensitivity on the current model; "
            "verify corroborating telemetry before containment."
        ),
    ) -> DetectionExplanation:
        """Compute exact leave-one-feature-out marginal contributions against benign baseline."""
        row = np.asarray(x_row, dtype=np.float64).reshape(-1)
        n_feat = len(row)
        base_score = float(score_fn(row.reshape(1, -1))[0])

        # Build batched perturbation matrix replacing one feature at a time with baseline median
        perturbed = np.repeat(row.reshape(1, -1), n_feat, axis=0)
        for idx in range(n_feat):
            perturbed[idx, idx] = self.baseline_vector[idx]

        perturbed_scores = np.asarray(score_fn(perturbed), dtype=np.float64)
        # Positive contribution means the feature's observed value pushes the malicious score UP
        contributions = base_score - perturbed_scores

        ranked_idx = np.argsort(-np.abs(contributions))[:top_k]
        top_contributors = [
            FeatureContribution(
                feature=self.feature_names[int(i)],
                contribution=round(float(contributions[int(i)]), 5),
            )
            for i in ranked_idx
        ]
        lead_names = ", ".join(c.feature for c in top_contributors[:3])
        summary = f"Top contributing behavioral features driving score ({base_score:.3f}): {lead_names}."
        return DetectionExplanation(
            method="LOCAL_SHAP_MARGINAL",
            top_contributors=top_contributors,
            summary=summary,
            known_limitations=known_limitations,
        )

    def evaluate_faithfulness(
        self,
        x_row: np.ndarray,
        score_fn: Callable[[np.ndarray], np.ndarray],
    ) -> FaithfulnessReport:
        """Measure Deletion AUC (lower = more faithful) and Insertion AUC (higher = more faithful)."""
        row = np.asarray(x_row, dtype=np.float64).reshape(-1)
        n_feat = len(row)
        explanation = self.explain_instance(row, score_fn, top_k=n_feat)
        name_to_idx = {name: i for i, name in enumerate(self.feature_names)}
        order = [name_to_idx[c.feature] for c in explanation.top_contributors]

        # Deletion curve: progressively replace top-attributed features with baseline
        del_batch = np.zeros((n_feat + 1, n_feat), dtype=np.float64)
        ins_batch = np.zeros((n_feat + 1, n_feat), dtype=np.float64)
        cur_del = row.copy()
        cur_ins = self.baseline_vector.copy()
        del_batch[0] = cur_del
        ins_batch[0] = cur_ins

        for step, feat_idx in enumerate(order, start=1):
            cur_del[feat_idx] = self.baseline_vector[feat_idx]
            cur_ins[feat_idx] = row[feat_idx]
            del_batch[step] = cur_del
            ins_batch[step] = cur_ins

        del_scores = np.asarray(score_fn(del_batch), dtype=np.float64)
        ins_scores = np.asarray(score_fn(ins_batch), dtype=np.float64)

        steps = np.linspace(0.0, 1.0, n_feat + 1)
        del_auc = float(np.trapezoid(del_scores, steps))
        ins_auc = float(np.trapezoid(ins_scores, steps))
        k3 = min(3, n_feat)
        drop_top3 = float(del_scores[0] - del_scores[k3])
        return FaithfulnessReport(
            deletion_auc=round(del_auc, 5),
            insertion_auc=round(ins_auc, 5),
            score_drop_top3=round(drop_top3, 5),
        )
