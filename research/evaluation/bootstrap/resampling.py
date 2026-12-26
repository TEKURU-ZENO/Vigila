"""Phase 13: Stratified, Grouped/Block, and Paired Bootstrap CIs + Holm-Bonferroni correction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from backend.detection.evaluation import compute_brier_score, compute_ece


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Point estimate with bootstrap 95% confidence interval."""

    point: float
    ci_low: float
    ci_high: float
    n_resamples: int
    seed: int
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "point": round(self.point, 5),
            "ci_95": [round(self.ci_low, 5), round(self.ci_high, 5)],
            "n_resamples": self.n_resamples,
            "seed": self.seed,
            "method": self.method,
        }


@dataclass(frozen=True, slots=True)
class PairedBootstrapTest:
    """Paired bootstrap comparison between Model A and Model B on identical held-out units."""

    metric: str
    model_a: str
    model_b: str
    diff_a_minus_b: float
    ci_95_low: float
    ci_95_high: float
    p_value_two_sided: float
    n_resamples: int
    adjusted_p_value: float | None = None
    significant_alpha_005: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "model_a": self.model_a,
            "model_b": self.model_b,
            "diff_a_minus_b": round(self.diff_a_minus_b, 5),
            "ci_95": [round(self.ci_95_low, 5), round(self.ci_95_high, 5)],
            "p_value_two_sided": round(self.p_value_two_sided, 6),
            "p_value_resolution_floor": round(1.0 / (self.n_resamples + 1), 6),
            "adjusted_p_value": round(self.adjusted_p_value, 6) if self.adjusted_p_value is not None else None,
            "significant_alpha_005": self.significant_alpha_005,
            "n_resamples": self.n_resamples,
        }


def _safe_metric(y: np.ndarray, s: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (s >= threshold).astype(int)
    pos = y == 1
    neg = y == 0
    fp = int(np.sum((y_pred == 1) & neg))
    tn = int(np.sum((y_pred == 0) & neg))
    has_both = bool(np.any(pos) and np.any(neg))
    return {
        "roc_auc": float(roc_auc_score(y, s)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y, s)) if has_both else float("nan"),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "ece": compute_ece(y, s),
        "brier": compute_brier_score(y, s),
    }


def stratified_bootstrap_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float = 0.5,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, BootstrapCI]:
    """Stratified bootstrap preserving positive/negative class counts in every resample."""
    y = np.asarray(y_true, dtype=int)
    s = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    point = _safe_metric(y, s, threshold)

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {k: BootstrapCI(v, v, v, n_resamples, seed, "stratified_degenerate") for k, v in point.items()}

    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {k: [] for k in point}
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    for _ in range(n_resamples):
        p_draw = pos_idx[rng.integers(0, n_pos, size=n_pos)]
        n_draw = neg_idx[rng.integers(0, n_neg, size=n_neg)]
        idx = np.concatenate([p_draw, n_draw])
        m = _safe_metric(y[idx], s[idx], threshold)
        for k, val in m.items():
            if not np.isnan(val):
                samples[k].append(val)

    out: dict[str, BootstrapCI] = {}
    for k, pt in point.items():
        arr = np.asarray(samples[k], dtype=float)
        if len(arr) == 0:
            out[k] = BootstrapCI(pt, pt, pt, n_resamples, seed, "stratified")
        else:
            lo, hi = np.quantile(arr, [0.025, 0.975])
            out[k] = BootstrapCI(pt, float(lo), float(hi), n_resamples, seed, "stratified")
    return out


def grouped_bootstrap_metric(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> BootstrapCI:
    """Cluster/block bootstrap resampling whole capture sessions or time-window blocks."""
    y = np.asarray(y_true, dtype=int)
    s = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    g = np.asarray(groups)
    unique_groups = np.unique(g)
    point = float(metric_fn(y, s))
    if len(unique_groups) < 2:
        return BootstrapCI(point, point, point, n_resamples, seed, "grouped_single_cluster")

    group_to_idx = {grp: np.where(g == grp)[0] for grp in unique_groups}
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    n_g = len(unique_groups)
    for _ in range(n_resamples):
        chosen = unique_groups[rng.integers(0, n_g, size=n_g)]
        idx = np.concatenate([group_to_idx[c] for c in chosen])
        if len(np.unique(y[idx])) < 2:
            continue
        val = float(metric_fn(y[idx], s[idx]))
        if not np.isnan(val):
            vals.append(val)

    if not vals:
        return BootstrapCI(point, point, point, n_resamples, seed, "grouped_block")
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return BootstrapCI(point, float(lo), float(hi), n_resamples, seed, "grouped_block")


def paired_bootstrap_compare(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    model_a: str,
    model_b: str,
    metric_name: str = "pr_auc",
    n_resamples: int = 2000,
    seed: int = 42,
) -> PairedBootstrapTest:
    """Paired stratified bootstrap test comparing two models on identical held-out observations."""
    y = np.asarray(y_true, dtype=int)
    sa = np.clip(np.asarray(scores_a, dtype=float), 0.0, 1.0)
    sb = np.clip(np.asarray(scores_b, dtype=float), 0.0, 1.0)
    fn = average_precision_score if metric_name == "pr_auc" else roc_auc_score

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    obs_diff = float(fn(y, sa) - fn(y, sb))

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    for i in range(n_resamples):
        idx = np.concatenate([pos_idx[rng.integers(0, n_pos, size=n_pos)], neg_idx[rng.integers(0, n_neg, size=n_neg)]])
        diffs[i] = float(fn(y[idx], sa[idx]) - fn(y[idx], sb[idx]))

    lo, hi = np.quantile(diffs, [0.025, 0.975])
    # Finite-sample Phipson-Smyth bootstrap p-value floor (count + 1) / (B + 1): never reports literal 0.0!
    count_le = int(np.sum(diffs <= 0.0))
    count_ge = int(np.sum(diffs >= 0.0))
    p_le = float((count_le + 1) / (n_resamples + 1))
    p_ge = float((count_ge + 1) / (n_resamples + 1))
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))
    return PairedBootstrapTest(
        metric=metric_name,
        model_a=model_a,
        model_b=model_b,
        diff_a_minus_b=obs_diff,
        ci_95_low=float(lo),
        ci_95_high=float(hi),
        p_value_two_sided=p_two_sided,
        n_resamples=n_resamples,
        significant_alpha_005=p_two_sided < 0.05,
    )


def apply_holm_bonferroni(tests: list[PairedBootstrapTest], *, alpha: float = 0.05) -> list[PairedBootstrapTest]:
    """Apply Holm-Bonferroni step-down multiple-testing correction across a family of paired tests."""
    m = len(tests)
    if m == 0:
        return []
    indexed = sorted(enumerate(tests), key=lambda kv: kv[1].p_value_two_sided)
    adjusted: dict[int, float] = {}
    running_max = 0.0
    for rank, (orig_idx, test) in enumerate(indexed):
        adj = min(1.0, (m - rank) * test.p_value_two_sided)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max

    return [
        PairedBootstrapTest(
            metric=t.metric,
            model_a=t.model_a,
            model_b=t.model_b,
            diff_a_minus_b=t.diff_a_minus_b,
            ci_95_low=t.ci_95_low,
            ci_95_high=t.ci_95_high,
            p_value_two_sided=t.p_value_two_sided,
            n_resamples=t.n_resamples,
            adjusted_p_value=adjusted[i],
            significant_alpha_005=adjusted[i] < alpha,
        )
        for i, t in enumerate(tests)
    ]
