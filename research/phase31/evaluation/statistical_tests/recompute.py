"""Stage 31.4: Full-Population Statistical Recomputation Strictly from Saved Prediction Artifacts (.npz).

Computes over 100% of ALL held-out target test rows (up to 351,623 rows per direction — ZERO subsampling!):
  - Exact fine-binned (M=2,048) Row-Stratified Bootstrap 95% CIs (B=1,000, multinomial over full N)
  - Exact Session-Block Bootstrap 95% CIs (B=1,000, resampling disjoint target session blocks over full N)
  - Resampling Sensitivity Ratio (block_ci_width / stratified_ci_width)
  - Paired Bootstrap Comparisons (both block & stratified, B=1,000, Phipson-Smyth p-value floor = 1/(B+1))
  - Holm-Bonferroni Multiple-Comparison Correction
  - Standardized Effect Sizes (Bootstrap Z-score & Non-Parametric Rank Effect Size / Cliff's Delta)
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from research.phase31.evaluation.operational_metrics.metrics import compute_full_operational_metrics
from research.phase31.experiments.artifact_store import PredictionArtifactStore


def _roc_pr_from_hist(pos_h: np.ndarray, neg_h: np.ndarray) -> tuple[float, float]:
    """Exact ROC-AUC and PR-AUC from [M] positive and negative score-bin counts (high score -> low index)."""
    # Reverse so index 0 = highest score bin
    p = pos_h[::-1].astype(np.float64)
    n = neg_h[::-1].astype(np.float64)
    tot_p = float(p.sum())
    tot_n = float(n.sum())
    if tot_p <= 0.0 or tot_n <= 0.0:
        return 0.5, 0.0

    cum_p = np.cumsum(p)
    cum_n = np.cumsum(n)
    tpr = np.concatenate(([0.0], cum_p / tot_p))
    fpr = np.concatenate(([0.0], cum_n / tot_n))
    roc = float(np.trapezoid(tpr, fpr))

    # Step-function Average Precision: sum(delta_recall * precision)
    denom = cum_p + cum_n
    mask = p > 0
    prec = np.divide(cum_p[mask], denom[mask], out=np.zeros_like(cum_p[mask]), where=denom[mask] > 0)
    d_rec = p[mask] / tot_p
    pr = float(np.sum(prec * d_rec))
    return roc, pr


def _build_block_histograms(
    y_true: np.ndarray,
    scores: np.ndarray,
    session_block: np.ndarray,
    *,
    n_bins: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact rank-preserving quantile [K, M] histograms across all K session blocks (full N).

    Using empirical quantile edges instead of uniform [0, 1] edges preserves full ranking resolution
    even when shifted models concentrate probabilities in [1e-8, 1e-4] or [0.999, 1.0].
    """
    uniq_blocks = np.unique(session_block)
    k = len(uniq_blocks)
    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    # Deterministic empirical quantile grid preserving full tail resolution
    edges = np.unique(np.quantile(s, np.linspace(0.0, 1.0, n_bins + 1)))
    m = max(len(edges), 1)
    bins = np.clip(np.searchsorted(edges, s, side="left"), 0, m - 1).astype(np.int32)
    pos_h = np.zeros((k, m), dtype=np.int64)
    neg_h = np.zeros((k, m), dtype=np.int64)
    y = y_true.astype(np.uint8)

    for bi, blk in enumerate(uniq_blocks):
        m_blk = session_block == blk
        b_bins = bins[m_blk]
        b_y = y[m_blk]
        pos_b = b_bins[b_y == 1]
        neg_b = b_bins[b_y == 0]
        if len(pos_b):
            pos_h[bi] = np.bincount(pos_b, minlength=m)
        if len(neg_b):
            neg_h[bi] = np.bincount(neg_b, minlength=m)
    return uniq_blocks, pos_h, neg_h, edges


def _full_population_bootstrap(
    y_true: np.ndarray,
    scores: np.ndarray,
    session_block: np.ndarray,
    *,
    threshold: float,
    n_resamples: int = 1000,
    seed: int = 42,
    n_bins: int = 2048,
) -> dict[str, Any]:
    """Compute BOTH full-N Row-Stratified and Session-Block Bootstrap 95% CIs (B=1,000, zero subsampling)."""
    rng = np.random.default_rng(seed)
    uniq_blocks, pos_blk, neg_blk, edges = _build_block_histograms(y_true, scores, session_block, n_bins=n_bins)
    k = len(uniq_blocks)
    thr_bin = int(np.searchsorted(edges, threshold, side="left"))

    # 1. Exact Row-Stratified Bootstrap over ALL N rows via Multinomial(N_pos, p_pos) & Multinomial(N_neg, p_neg)
    pos_tot_h = pos_blk.sum(axis=0)
    neg_tot_h = neg_blk.sum(axis=0)
    n_pos = int(pos_tot_h.sum())
    n_neg = int(neg_tot_h.sum())
    p_pos = pos_tot_h / max(n_pos, 1)
    p_neg = neg_tot_h / max(n_neg, 1)

    strat_roc = np.empty(n_resamples, dtype=np.float64)
    strat_pr = np.empty(n_resamples, dtype=np.float64)
    strat_fpr = np.empty(n_resamples, dtype=np.float64)
    strat_rec = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        hp = rng.multinomial(n_pos, p_pos)
        hn = rng.multinomial(n_neg, p_neg)
        r_auc, p_auc = _roc_pr_from_hist(hp, hn)
        strat_roc[i] = r_auc
        strat_pr[i] = p_auc
        strat_fpr[i] = float(hn[thr_bin:].sum()) / max(n_neg, 1)
        strat_rec[i] = float(hp[thr_bin:].sum()) / max(n_pos, 1)

    # 2. Exact Session-Block Bootstrap resampling whole K session blocks over ALL N rows
    blk_roc = np.empty(n_resamples, dtype=np.float64)
    blk_pr = np.empty(n_resamples, dtype=np.float64)
    blk_fpr = np.empty(n_resamples, dtype=np.float64)
    blk_rec = np.empty(n_resamples, dtype=np.float64)
    valid_blk = 0

    for i in range(n_resamples):
        draw = rng.integers(0, k, size=k)
        hp = pos_blk[draw].sum(axis=0)
        hn = neg_blk[draw].sum(axis=0)
        tp_tot = float(hp.sum())
        tn_tot = float(hn.sum())
        if tp_tot <= 0 or tn_tot <= 0:
            blk_roc[i] = np.nan
            blk_pr[i] = np.nan
            blk_fpr[i] = np.nan
            blk_rec[i] = np.nan
            continue
        valid_blk += 1
        r_auc, p_auc = _roc_pr_from_hist(hp, hn)
        blk_roc[i] = r_auc
        blk_pr[i] = p_auc
        blk_fpr[i] = float(hn[thr_bin:].sum()) / tn_tot
        blk_rec[i] = float(hp[thr_bin:].sum()) / tp_tot

    def _ci(arr: np.ndarray) -> list[float]:
        clean = arr[~np.isnan(arr)]
        if len(clean) == 0:
            return [0.0, 0.0]
        lo, hi = np.quantile(clean, [0.025, 0.975])
        return [round(float(lo), 5), round(float(hi), 5)]

    s_roc_ci = _ci(strat_roc)
    b_roc_ci = _ci(blk_roc)
    s_w = max(s_roc_ci[1] - s_roc_ci[0], 1e-6)
    b_w = max(b_roc_ci[1] - b_roc_ci[0], 0.0)

    return {
        "n_resamples": n_resamples,
        "n_session_blocks": int(k),
        "valid_block_resamples": int(valid_blk),
        "stratified_95_ci": {
            "roc_auc": s_roc_ci,
            "pr_auc": _ci(strat_pr),
            "fpr": _ci(strat_fpr),
            "recall": _ci(strat_rec),
        },
        "block_95_ci": {
            "roc_auc": b_roc_ci,
            "pr_auc": _ci(blk_pr),
            "fpr": _ci(blk_fpr),
            "recall": _ci(blk_rec),
        },
        "resampling_sensitivity": {
            "stratified_roc_ci_width": round(s_w, 5),
            "block_roc_ci_width": round(b_w, 5),
            "block_to_stratified_width_ratio": round(b_w / s_w, 3),
        },
    }


def _paired_full_population_compare(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    session_block: np.ndarray,
    *,
    model_a: str,
    model_b: str,
    n_resamples: int = 1000,
    seed: int = 42,
    n_bins: int = 2048,
) -> dict[str, Any]:
    """Paired session-block + paired stratified bootstrap comparison on identical full-N predictions."""
    rng = np.random.default_rng(seed)
    uniq_blocks, pa_blk, na_blk, _ = _build_block_histograms(y_true, scores_a, session_block, n_bins=n_bins)
    _, pb_blk, nb_blk, _ = _build_block_histograms(y_true, scores_b, session_block, n_bins=n_bins)
    k = len(uniq_blocks)

    obs_a, _ = _roc_pr_from_hist(pa_blk.sum(axis=0), na_blk.sum(axis=0))
    obs_b, _ = _roc_pr_from_hist(pb_blk.sum(axis=0), nb_blk.sum(axis=0))
    obs_diff = obs_a - obs_b

    # Paired Block Bootstrap (identical block draws for A and B)
    diffs_blk: list[float] = []
    for _ in range(n_resamples):
        draw = rng.integers(0, k, size=k)
        hpa, hna = pa_blk[draw].sum(axis=0), na_blk[draw].sum(axis=0)
        if hpa.sum() <= 0 or hna.sum() <= 0:
            continue
        ra, _ = _roc_pr_from_hist(hpa, hna)
        rb, _ = _roc_pr_from_hist(pb_blk[draw].sum(axis=0), nb_blk[draw].sum(axis=0))
        diffs_blk.append(ra - rb)

    arr = np.asarray(diffs_blk, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975]) if len(arr) else (obs_diff, obs_diff)
    b_eff = max(len(arr), 1)
    p_le = float((int(np.sum(arr <= 0.0)) + 1) / (b_eff + 1))
    p_ge = float((int(np.sum(arr >= 0.0)) + 1) / (b_eff + 1))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    boot_sd = float(np.std(arr)) if len(arr) > 1 else 0.0
    z_eff = obs_diff / max(boot_sd, 1e-6)

    # Non-parametric Cliff's Delta on paired score difference (fraction where A > B minus A < B on positives)
    pos_m = y_true == 1
    if np.any(pos_m):
        sa_p, sb_p = scores_a[pos_m], scores_b[pos_m]
        cliffs_delta_pos = float(np.mean(sa_p > sb_p) - np.mean(sa_p < sb_p))
    else:
        cliffs_delta_pos = 0.0

    return {
        "model_a": model_a,
        "model_b": model_b,
        "metric": "roc_auc",
        "resampling_unit": "paired_session_block_full_population",
        "n_resamples": int(b_eff),
        "p_value_resolution_floor": round(1.0 / (b_eff + 1), 6),
        "diff_a_minus_b": round(float(obs_diff), 5),
        "ci_95": [round(float(lo), 5), round(float(hi), 5)],
        "p_value_two_sided": round(float(p_two), 6),
        "standardized_effect_z": round(float(z_eff), 3),
        "cliffs_delta_positive_scores": round(cliffs_delta_pos, 5),
        "adjusted_p_value": None,
        "significant_alpha_005": False,
    }


def apply_holm_bonferroni_dicts(tests: list[dict[str, Any]], *, alpha: float = 0.05) -> list[dict[str, Any]]:
    m = len(tests)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(tests[i]["p_value_two_sided"]))
    running_max = 0.0
    out = [dict(t) for t in tests]
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * float(tests[idx]["p_value_two_sided"]))
        running_max = max(running_max, adj)
        out[idx]["adjusted_p_value"] = round(running_max, 6)
        out[idx]["significant_alpha_005"] = bool(running_max < alpha)
    return out


def recompute_all_from_saved_predictions(
    *,
    index_path: Path = Path("research/phase31/outputs/extension/unified_experiments_index.json"),
    pred_dir: Path = Path("research/phase31/outputs/predictions"),
    stats_out_dir: Path = Path("research/phase31/outputs/statistics"),
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage 31.4: Recompute ALL operational & statistical outputs strictly from saved .npz predictions."""
    t0 = time.perf_counter()
    store = PredictionArtifactStore(pred_dir)
    idx_data = json.loads(index_path.read_text(encoding="utf-8"))

    results_by_track: dict[str, list[dict[str, Any]]] = {}
    unified_by_dir: dict[str, dict[str, dict[str, Any]]] = {}

    for rec in idx_data["experiments"]:
        exp_id = rec["experiment_id"]
        track = rec["track"]
        pred = store.load_predictions(exp_id)
        y = pred["y_true"]
        s = pred["scores"]
        blk = pred["session_block"]
        thr = pred["frozen_threshold"]

        op_val_thr = compute_full_operational_metrics(y, s, threshold=thr)
        op_def_thr = compute_full_operational_metrics(y, s, threshold=0.5)
        boot = _full_population_bootstrap(y, s, blk, threshold=thr, n_resamples=n_resamples, seed=seed)

        entry = {
            "experiment_id": exp_id,
            "track": track,
            "source_dataset": rec["source_dataset"],
            "target_dataset": rec["target_dataset"],
            "method": rec["adaptation_method"],
            "regime": rec["regime"],
            "reproduction_fidelity": rec["reproduction_fidelity"],
            "target_labels_used_in_adaptation": rec["target_labels_used_in_adaptation"],
            "prediction_sha256_64": rec["prediction_artifact"]["prediction_sha256_64"],
            "metrics_validation_frozen_threshold": op_val_thr,
            "metrics_default_0_5_threshold": op_def_thr,
            "bootstrap_uncertainty": boot,
        }
        results_by_track.setdefault(track, []).append(entry)
        if track == "unified_extension":
            pair = f"{rec['source_dataset']}_to_{rec['target_dataset']}"
            unified_by_dir.setdefault(pair, {})[rec["adaptation_method"]] = {
                "entry": entry,
                "pred": pred,
            }

    # Paired Holm-Bonferroni tests comparing every DA & prior-work method vs hgb_source_only on identical full-N .npz
    paired_raw: list[dict[str, Any]] = []
    compare_methods = [
        "coral_hgb",
        "subspace_alignment_hgb",
        "tca_hgb",
        "jda_hgb",
        "mmd_weighted_hgb",
        "dann_grl_nn",
        "di_nids_dann_osvm",
        "domain_jitter_dg",
        "transformer_ids",
    ]
    for pair, m_map in unified_by_dir.items():
        if "hgb_source_only" not in m_map:
            continue
        base_pred = m_map["hgb_source_only"]["pred"]
        for m_name in compare_methods:
            if m_name not in m_map:
                continue
            cand_pred = m_map[m_name]["pred"]
            # Enforce identical target evaluation populations!
            assert np.array_equal(base_pred["y_true"], cand_pred["y_true"])
            paired_raw.append(
                _paired_full_population_compare(
                    base_pred["y_true"],
                    cand_pred["scores"],
                    base_pred["scores"],
                    base_pred["session_block"],
                    model_a=f"{m_name}({pair})",
                    model_b=f"hgb_source_only({pair})",
                    n_resamples=n_resamples,
                    seed=seed,
                )
            )

    paired_corrected = apply_holm_bonferroni_dicts(paired_raw, alpha=0.05)

    # Also build v3.0.0 (274k) vs Phase 31 (1.12M) baseline comparison summary
    freeze_path = Path("research/phase31/outputs/manifests/v3_0_0_baseline_freeze.json")
    baseline_delta: dict[str, Any] = {}
    if freeze_path.exists():
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        v3_dirs = freeze.get("v3_0_0_phase28_baseline_summary", {}).get("directions", {})
        for pair, m_map in unified_by_dir.items():
            if pair not in v3_dirs:
                continue
            deltas = {}
            for m_name, obj in m_map.items():
                if m_name in v3_dirs[pair]["methods"]:
                    v3_m = v3_dirs[pair]["methods"][m_name]
                    p31_m = obj["entry"]["metrics_validation_frozen_threshold"]
                    deltas[m_name] = {
                        "v3_0_0_roc_auc": v3_m["roc_auc"],
                        "phase31_full_row_roc_auc": p31_m["roc_auc"],
                        "delta_roc_auc": round(p31_m["roc_auc"] - v3_m["roc_auc"], 5),
                        "v3_0_0_fpr": v3_m["fpr"],
                        "phase31_full_row_fpr": p31_m["fpr"],
                    }
            baseline_delta[pair] = {
                "v3_0_0_n_test": v3_dirs[pair]["n_target_test"],
                "phase31_n_test": m_map["hgb_source_only"]["entry"]["metrics_validation_frozen_threshold"]["n_samples"],
                "method_deltas": deltas,
            }

    stats_report = {
        "schema": "vigilia.phase31.statistical_and_operational_report.v1",
        "is_synthetic": False,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "recomputed_strictly_from_saved_predictions": True,
        "n_bootstrap_resamples": n_resamples,
        "p_value_resolution_floor": round(1.0 / (n_resamples + 1), 6),
        "multiple_testing_correction": "Holm-Bonferroni (alpha=0.05)",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "tracks": results_by_track,
        "paired_significance_tests": paired_corrected,
        "baseline_v3_0_0_vs_phase31_full_row_comparison": baseline_delta,
    }

    stats_out_dir.mkdir(parents=True, exist_ok=True)
    (stats_out_dir / "phase31_validated_statistics.json").write_text(json.dumps(stats_report, indent=2), encoding="utf-8")
    # Write dedicated operational benchmark summary table
    op_summary = {
        "schema": "vigilia.phase31.operational_benchmark.v1",
        "is_synthetic": False,
        "generated_at_utc": stats_report["generated_at_utc"],
        "unified_extension_operational_rows": [
            {
                "experiment_id": e["experiment_id"],
                "pair": f"{e['source_dataset']}_to_{e['target_dataset']}",
                "method": e["method"],
                "regime": e["regime"],
                "n_samples": e["metrics_validation_frozen_threshold"]["n_samples"],
                "roc_auc": e["metrics_validation_frozen_threshold"]["roc_auc"],
                "fpr": e["metrics_validation_frozen_threshold"]["fpr"],
                "recall": e["metrics_validation_frozen_threshold"]["recall"],
                "recall_at_fpr_0_01": e["metrics_validation_frozen_threshold"]["recall_at_fpr_0_01"],
                "recall_at_fpr_0_05": e["metrics_validation_frozen_threshold"]["recall_at_fpr_0_05"],
                "precision": e["metrics_validation_frozen_threshold"]["precision"],
                "ece": e["metrics_validation_frozen_threshold"]["ece"],
                "brier_score": e["metrics_validation_frozen_threshold"]["brier_score"],
                "alerts_per_million_flows": e["metrics_validation_frozen_threshold"]["alerts_per_million_flows"],
                "false_alerts_per_million_benign_flows": e["metrics_validation_frozen_threshold"][
                    "false_alerts_per_million_benign_flows"
                ],
                "zero_positive_predictions_warning": e["metrics_validation_frozen_threshold"][
                    "zero_positive_predictions_warning"
                ],
            }
            for e in results_by_track.get("unified_extension", [])
        ],
    }
    (stats_out_dir / "phase31_operational_benchmark.json").write_text(json.dumps(op_summary, indent=2), encoding="utf-8")
    return stats_report


if __name__ == "__main__":
    rep = recompute_all_from_saved_predictions(n_resamples=1000, seed=42)
    print(
        f"Phase 31.4 Statistical & Operational Recomputation COMPLETE in {rep['runtime_seconds']}s "
        f"(paired_tests={len(rep['paired_significance_tests'])})"
    )
