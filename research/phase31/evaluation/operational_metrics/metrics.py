"""Stage 31.4: Exact Operational, Calibration & Fixed-FPR Metrics Computed from Full Saved Predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)


def compute_ece_brier(y_true: np.ndarray, scores: np.ndarray, *, n_bins: int = 15) -> tuple[float, float]:
    """Exact 15-bin Expected Calibration Error (ECE) and Brier score over 100% of rows."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    n = max(len(y), 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc = float(np.mean(y[mask]))
        conf = float(np.mean(p[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return float(ece), brier


def recall_at_fixed_fpr(y_true: np.ndarray, scores: np.ndarray, *, max_fpr: float) -> float:
    """Exact Recall at fixed FPR ceiling computed on full target ROC curve (threshold-free operational budget)."""
    y = np.asarray(y_true, dtype=np.uint8)
    if len(np.unique(y)) < 2:
        return 0.0
    fpr_arr, tpr_arr, _ = roc_curve(y, scores)
    valid = np.where(fpr_arr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(np.max(tpr_arr[valid]))


def compute_full_operational_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Compute exact full-row discrimination, operating-point, calibration, and SOC alert-volume metrics."""
    y = np.asarray(y_true, dtype=np.uint8)
    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    y_hat = (s >= threshold).astype(np.uint8)

    tp = int(np.sum((y == 1) & (y_hat == 1)))
    fp = int(np.sum((y == 0) & (y_hat == 1)))
    tn = int(np.sum((y == 0) & (y_hat == 0)))
    fn = int(np.sum((y == 1) & (y_hat == 0)))
    n_pos = tp + fn
    n_neg = fp + tn

    precision = tp / max(tp + fp, 1)
    recall = tp / max(n_pos, 1)
    fpr = fp / max(n_neg, 1)
    fnr = fn / max(n_pos, 1)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-12) if (precision + recall) > 0 else 0.0

    roc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else 0.5
    pr = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else 0.0
    bal_acc = float(balanced_accuracy_score(y, y_hat))
    mcc = float(matthews_corrcoef(y, y_hat)) if len(np.unique(y_hat)) > 1 else 0.0
    ece, brier = compute_ece_brier(y, s)

    alerts_per_million = 1_000_000.0 * ((tp + fp) / max(n, 1))
    false_alerts_per_million_benign = 1_000_000.0 * fpr
    zero_pos = (tp + fp) == 0

    return {
        "n_samples": int(n),
        "n_positives": int(n_pos),
        "n_negatives": int(n_neg),
        "threshold_used": round(float(threshold), 6),
        "roc_auc": round(roc, 5),
        "pr_auc": round(pr, 5),
        "score_inverted_diagnostic_below_0_5": bool(roc < 0.5),
        "diagnostic_inverted_roc_auc": round(float(1.0 - roc), 5),
        "precision": round(float(precision), 5),
        "recall": round(float(recall), 5),
        "fpr": round(float(fpr), 5),
        "fnr": round(float(fnr), 5),
        "f1": round(float(f1), 5),
        "balanced_accuracy": round(bal_acc, 5),
        "mcc": round(mcc, 5),
        "zero_positive_predictions_warning": bool(zero_pos),
        "recall_at_fpr_0_01": round(recall_at_fixed_fpr(y, s, max_fpr=0.01), 5),
        "recall_at_fpr_0_05": round(recall_at_fixed_fpr(y, s, max_fpr=0.05), 5),
        "recall_at_fpr_0_10": round(recall_at_fixed_fpr(y, s, max_fpr=0.10), 5),
        "ece": round(ece, 5),
        "brier_score": round(brier, 5),
        "alerts_per_million_flows": round(alerts_per_million, 2),
        "false_alerts_per_million_benign_flows": round(false_alerts_per_million_benign, 2),
    }
