"""Phase 13: Validation-only threshold selection, operational cost/alert volume, and score-inversion diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score


@dataclass(frozen=True, slots=True)
class OperatingPointReport:
    """Operational metrics evaluated at a frozen validation-selected threshold."""

    threshold: float
    selection_criterion: str
    precision: float
    recall: float
    f1: float
    fpr: float
    fnr: float
    alerts_per_million_flows: float
    expected_operational_cost: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": round(self.threshold, 5),
            "selection_criterion": self.selection_criterion,
            "precision": round(self.precision, 5),
            "recall": round(self.recall, 5),
            "f1": round(self.f1, 5),
            "fpr": round(self.fpr, 5),
            "fnr": round(self.fnr, 5),
            "alerts_per_million_flows": round(self.alerts_per_million_flows, 1),
            "expected_operational_cost": round(self.expected_operational_cost, 4),
        }


@dataclass(frozen=True, slots=True)
class ScoreOrientationDiagnostic:
    """Diagnostic-only check for below-chance ROC-AUC (< 0.5) to separate inversion from domain shift.

    NEVER used to invert a deployed model; strictly a scientific diagnostic.
    """

    roc_auc_original: float
    roc_auc_inverted_diagnostic: float
    pr_auc_original: float
    pr_auc_inverted_diagnostic: float
    positive_score_mean: float
    negative_score_mean: float
    below_chance_detected: bool
    diagnostic_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "roc_auc_original": round(self.roc_auc_original, 5),
            "roc_auc_inverted_diagnostic": round(self.roc_auc_inverted_diagnostic, 5),
            "pr_auc_original": round(self.pr_auc_original, 5),
            "pr_auc_inverted_diagnostic": round(self.pr_auc_inverted_diagnostic, 5),
            "positive_score_mean": round(self.positive_score_mean, 5),
            "negative_score_mean": round(self.negative_score_mean, 5),
            "below_chance_detected": self.below_chance_detected,
            "diagnostic_note": self.diagnostic_note,
        }


def select_validation_threshold(
    y_val_binary: np.ndarray,
    val_scores: np.ndarray,
    *,
    max_fpr: float = 0.05,
) -> float:
    """Freeze an operating threshold strictly on validation data maximizing recall under an FPR cap."""
    y = np.asarray(y_val_binary, dtype=int)
    s = np.clip(np.asarray(val_scores, dtype=float), 0.0, 1.0)
    benign_scores = s[y == 0]
    if len(benign_scores) == 0:
        return 0.5

    # Candidate grid across validation quantiles + standard points
    candidates = np.unique(np.concatenate([np.quantile(s, np.linspace(0.05, 0.99, 40)), np.array([0.1, 0.25, 0.5, 0.75])]))
    best_thresh = float(np.quantile(benign_scores, 1.0 - max_fpr))
    best_recall = -1.0

    for thr in candidates:
        pred = (s >= thr).astype(int)
        fp = int(np.sum((pred == 1) & (y == 0)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        fpr = fp / max(fp + tn, 1)
        if fpr <= max_fpr:
            rec = float(recall_score(y, pred, zero_division=0))
            if rec > best_recall:
                best_recall = rec
                best_thresh = float(thr)
    return float(np.clip(best_thresh, 1e-4, 0.9999))


def evaluate_operating_point(
    y_test_binary: np.ndarray,
    test_scores: np.ndarray,
    *,
    frozen_threshold: float,
    selection_criterion: str,
    cost_fp: float = 1.0,
    cost_fn: float = 5.0,
) -> OperatingPointReport:
    """Evaluate operational metrics at a pre-frozen threshold (never tuned on test data)."""
    y = np.asarray(y_test_binary, dtype=int)
    s = np.clip(np.asarray(test_scores, dtype=float), 0.0, 1.0)
    pred = (s >= frozen_threshold).astype(int)

    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))

    prec = float(precision_score(y, pred, zero_division=0))
    rec = float(recall_score(y, pred, zero_division=0))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    alerts_per_m = (float(np.sum(pred == 1)) / max(len(y), 1)) * 1_000_000.0
    exp_cost = (cost_fp * fp + cost_fn * fn) / max(len(y), 1)

    return OperatingPointReport(
        threshold=frozen_threshold,
        selection_criterion=selection_criterion,
        precision=prec,
        recall=rec,
        f1=f1,
        fpr=fpr,
        fnr=fnr,
        alerts_per_million_flows=alerts_per_m,
        expected_operational_cost=exp_cost,
    )


def diagnose_score_orientation(y_true_binary: np.ndarray, scores: np.ndarray) -> ScoreOrientationDiagnostic:
    """Diagnose whether ROC-AUC < 0.5 stems from inverted domain features vs random noise."""
    y = np.asarray(y_true_binary, dtype=int)
    s = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    inv = 1.0 - s
    has_both = len(np.unique(y)) == 2

    roc_orig = float(roc_auc_score(y, s)) if has_both else 0.5
    roc_inv = float(roc_auc_score(y, inv)) if has_both else 0.5
    pr_orig = float(average_precision_score(y, s)) if has_both else 0.0
    pr_inv = float(average_precision_score(y, inv)) if has_both else 0.0
    pos_mean = float(np.mean(s[y == 1])) if np.any(y == 1) else 0.0
    neg_mean = float(np.mean(s[y == 0])) if np.any(y == 0) else 0.0
    below = roc_orig < 0.5

    if below:
        note = (
            f"DIAGNOSTIC ONLY (DO NOT INVERT MODEL): ROC-AUC={roc_orig:.3f} < 0.50 "
            f"(pos_mean={pos_mean:.4f} < neg_mean={neg_mean:.4f}); indicates severe covariate/feature "
            "distribution inversion between source and target domains."
        )
    else:
        note = f"Score orientation consistent (ROC-AUC={roc_orig:.3f} >= 0.50)."

    return ScoreOrientationDiagnostic(
        roc_auc_original=roc_orig,
        roc_auc_inverted_diagnostic=roc_inv,
        pr_auc_original=pr_orig,
        pr_auc_inverted_diagnostic=pr_inv,
        positive_score_mean=pos_mean,
        negative_score_mean=neg_mean,
        below_chance_detected=below,
        diagnostic_note=note,
    )
