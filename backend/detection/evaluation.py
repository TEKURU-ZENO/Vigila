"""Comprehensive DetectionEvaluator covering all EVALUATION_PROTOCOL.md Section 4A metrics."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(slots=True)
class DetectionMetricsReport:
    """Multi-axis evaluation report — never relies on accuracy alone."""

    model_name: str
    n_samples: int
    precision_binary: float
    recall_binary: float
    f1_binary: float
    macro_f1: float
    pr_auc_binary: float
    roc_auc_binary: float
    fpr: float
    fnr: float
    ece: float | None = None
    brier_score: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    throughput_eps: float | None = None
    per_class_f1: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "n_samples": self.n_samples,
            "precision_binary": round(self.precision_binary, 5),
            "recall_binary": round(self.recall_binary, 5),
            "f1_binary": round(self.f1_binary, 5),
            "macro_f1": round(self.macro_f1, 5),
            "pr_auc_binary": round(self.pr_auc_binary, 5),
            "roc_auc_binary": round(self.roc_auc_binary, 5),
            "fpr": round(self.fpr, 5),
            "fnr": round(self.fnr, 5),
            "ece": round(self.ece, 5) if self.ece is not None else None,
            "brier_score": round(self.brier_score, 5) if self.brier_score is not None else None,
            "latency_p50_ms": round(self.latency_p50_ms, 3) if self.latency_p50_ms is not None else None,
            "latency_p95_ms": round(self.latency_p95_ms, 3) if self.latency_p95_ms is not None else None,
            "throughput_eps": round(self.throughput_eps, 2) if self.throughput_eps is not None else None,
            "per_class_f1": {k: round(v, 5) for k, v in self.per_class_f1.items()},
        }


def compute_ece(y_true_binary: np.ndarray, probs: np.ndarray, *, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    y = np.asarray(y_true_binary, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y), 1)
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y[mask]))
        conf = float(np.mean(p[mask]))
        ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def compute_brier_score(y_true_binary: np.ndarray, probs: np.ndarray) -> float:
    """Compute binary Brier calibration score (lower is better)."""
    y = np.asarray(y_true_binary, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


class DetectionEvaluator:
    """Evaluates anomaly detectors and multi-class classifiers under imbalanced security workloads."""

    @staticmethod
    def evaluate_binary(
        *,
        model_name: str,
        y_true_binary: np.ndarray,
        malicious_scores: np.ndarray,
        threshold: float = 0.5,
    ) -> DetectionMetricsReport:
        y_true = np.asarray(y_true_binary, dtype=int)
        scores = np.clip(np.asarray(malicious_scores, dtype=float), 0.0, 1.0)
        y_pred = (scores >= threshold).astype(int)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(fn + tp, 1)

        has_both = len(np.unique(y_true)) == 2
        pr_auc = float(average_precision_score(y_true, scores)) if has_both else 0.0
        roc_auc = float(roc_auc_score(y_true, scores)) if has_both else 0.0

        return DetectionMetricsReport(
            model_name=model_name,
            n_samples=len(y_true),
            precision_binary=float(precision_score(y_true, y_pred, zero_division=0)),
            recall_binary=float(recall_score(y_true, y_pred, zero_division=0)),
            f1_binary=float(f1_score(y_true, y_pred, zero_division=0)),
            macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            pr_auc_binary=pr_auc,
            roc_auc_binary=roc_auc,
            fpr=fpr,
            fnr=fnr,
            ece=compute_ece(y_true, scores),
            brier_score=compute_brier_score(y_true, scores),
        )

    @staticmethod
    def evaluate_multiclass(
        *,
        model_name: str,
        y_true_labels: list[str] | np.ndarray,
        y_pred_labels: list[str] | np.ndarray,
        malicious_probs: np.ndarray,
        benign_label: str = "BENIGN",
    ) -> DetectionMetricsReport:
        y_true_arr = np.asarray(y_true_labels, dtype=str)
        y_pred_arr = np.asarray(y_pred_labels, dtype=str)
        y_true_bin = (y_true_arr != benign_label).astype(int)
        y_pred_bin = (y_pred_arr != benign_label).astype(int)

        cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(fn + tp, 1)

        scores = np.clip(np.asarray(malicious_probs, dtype=float), 0.0, 1.0)
        has_both = len(np.unique(y_true_bin)) == 2
        pr_auc = float(average_precision_score(y_true_bin, scores)) if has_both else 0.0
        roc_auc = float(roc_auc_score(y_true_bin, scores)) if has_both else 0.0

        classes = sorted(set(y_true_arr.tolist()) | set(y_pred_arr.tolist()))
        per_class_vals = f1_score(y_true_arr, y_pred_arr, labels=classes, average=None, zero_division=0)
        per_class = {cls: float(val) for cls, val in zip(classes, per_class_vals, strict=True)}

        return DetectionMetricsReport(
            model_name=model_name,
            n_samples=len(y_true_arr),
            precision_binary=float(precision_score(y_true_bin, y_pred_bin, zero_division=0)),
            recall_binary=float(recall_score(y_true_bin, y_pred_bin, zero_division=0)),
            f1_binary=float(f1_score(y_true_bin, y_pred_bin, zero_division=0)),
            macro_f1=float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
            pr_auc_binary=pr_auc,
            roc_auc_binary=roc_auc,
            fpr=fpr,
            fnr=fnr,
            ece=compute_ece(y_true_bin, scores),
            brier_score=compute_brier_score(y_true_bin, scores),
            per_class_f1=per_class,
        )

    @staticmethod
    def benchmark_latency(
        predict_fn: Callable[[np.ndarray], Any],
        x_sample: np.ndarray,
        *,
        batch_size: int = 64,
        runs: int = 5,
    ) -> tuple[float, float, float]:
        """Measure inference latency (p50 ms, p95 ms) and throughput (events/sec)."""
        if len(x_sample) == 0:
            return 0.0, 0.0, 0.0
        latencies_ms: list[float] = []
        total_events = 0
        total_sec = 0.0

        for _ in range(runs):
            for start in range(0, len(x_sample), batch_size):
                batch = x_sample[start : start + batch_size]
                t0 = time.perf_counter()
                predict_fn(batch)
                dt = time.perf_counter() - t0
                latencies_ms.append(dt * 1000.0)
                total_events += len(batch)
                total_sec += dt

        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        eps = float(total_events) / max(total_sec, 1e-9)
        return p50, p95, eps
