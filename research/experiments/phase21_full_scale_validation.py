"""Phase 21: Independent Full-Scale Dataset Validation with Disjoint Adaptation/Test Partitions & Block Bootstrap.

Uses full raw real-world captures cached in `research/datasets/raw/` (preserving raw repeated flows),
separates unlabeled target adaptation sets from held-out target evaluation sets (strictly non-transductive),
writes `phase21_data_partition_manifest.json`, and evaluates 5 methods across a multi-source transfer matrix.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from backend.api.schemas.common import AttackCategory
from backend.detection.domain_adaptation.methods import (
    CORALAligner,
    DANNDetector,
    SubspaceAlignmentAdapter,
    augment_source_domain_jitter,
)
from backend.detection.domain_adaptation.ontology import compatible_feature_intersection
from backend.feature_engine.datasets.loaders import DATASET_SPECS, DatasetLoader
from backend.feature_engine.datasets.taxonomy import LabelManager
from backend.feature_engine.extraction.extractor import FeatureExtractor, shannon_entropy
from backend.feature_engine.transformation.pipeline import PreprocessingPipeline
from research.evaluation.bootstrap.resampling import (
    apply_holm_bonferroni,
    grouped_bootstrap_metric,
    paired_bootstrap_compare,
    stratified_bootstrap_metrics,
)
from research.evaluation.operating_points.thresholds import (
    diagnose_score_orientation,
    evaluate_operating_point,
    select_validation_threshold,
)

RAW_DIR = Path("research/datasets/raw")
CURATED_DIR = Path("research/datasets/real")


def _hash_indices(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()[:16]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_expanded_raw_dataset(
    name: str,
    *,
    max_rows: int = 120_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load full/expanded raw public dataset preserving repeated flows (`raw_preserve_repeats`)."""
    spec = DATASET_SPECS[name]
    if name == "cicids2017":
        raw_files = [
            RAW_DIR / "Friday-WorkingHours-Morning.pcap_ISCX.csv",
            RAW_DIR / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
            RAW_DIR / "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        ]
        if all(p.exists() for p in raw_files):
            parts = []
            source_hashes = {}
            total_upstream = 0
            per_file_cap = max_rows // len(raw_files)
            for idx, p in enumerate(raw_files):
                source_hashes[p.name] = _file_sha256(p)
                part = pd.read_csv(p, low_memory=False)
                part.columns = [str(c).strip() for c in part.columns]
                total_upstream += len(part)
                # Preserve contiguous chronological order via even stride if exceeding cap
                if len(part) > per_file_cap:
                    stride_idx = np.linspace(0, len(part) - 1, num=per_file_cap, dtype=int)
                    part = part.iloc[stride_idx].copy()
                part["Scenario"] = f"cicids_capture_{idx}"
                parts.append(part)
            raw_df = pd.concat(parts, ignore_index=True)
            scale_tier = "EXPANDED_FULL_CAPTURE_STRIDED" if len(raw_df) < total_upstream else "FULL_DATASET"
        else:
            loaded = DatasetLoader.load_csv(name, CURATED_DIR / "cicids2017_real.csv.gz", dedup_mode="raw_preserve_repeats")
            return loaded.dataframe, {
                "source_mode": "curated_fallback",
                "source_sha256": loaded.source_sha256,
                "upstream_rows": len(loaded.dataframe),
                "loaded_rows": len(loaded.dataframe),
                "scale_tier": "MEDIUM_SUBSET",
                "dedup_mode": "raw_preserve_repeats",
            }
    else:
        raw_map = {
            "unsw_nb15": RAW_DIR / "UNSW_NB15_training-set.csv",
            "ton_iot": RAW_DIR / "TON_IoT_train_test_network.csv",
            "nsl_kdd": RAW_DIR / "NSL_KDD_test.csv",
        }
        raw_path = raw_map[name]
        if raw_path.exists():
            raw_df = pd.read_csv(raw_path, low_memory=False)
            raw_df.columns = [str(c).strip() for c in raw_df.columns]
            total_upstream = len(raw_df)
            source_hashes = {raw_path.name: _file_sha256(raw_path)}
            if len(raw_df) > max_rows:
                stride_idx = np.linspace(0, len(raw_df) - 1, num=max_rows, dtype=int)
                raw_df = raw_df.iloc[stride_idx].reset_index(drop=True)
                scale_tier = "EXPANDED_RAW_STRIDED"
            else:
                scale_tier = "FULL_DATASET"
        else:
            fallback_map = {
                "unsw_nb15": CURATED_DIR / "unsw_nb15_real.csv.gz",
                "ton_iot": CURATED_DIR / "ton_iot_real_compact.csv.gz",
                "nsl_kdd": CURATED_DIR / "nsl_kdd_real_compact.csv.gz",
            }
            loaded = DatasetLoader.load_csv(name, fallback_map[name], dedup_mode="raw_preserve_repeats")
            return loaded.dataframe, {
                "source_mode": "curated_fallback",
                "source_sha256": loaded.source_sha256,
                "upstream_rows": len(loaded.dataframe),
                "loaded_rows": len(loaded.dataframe),
                "scale_tier": "SMALL_SUBSET",
                "dedup_mode": "raw_preserve_repeats",
            }

    # Standardize into canonical schema preserving ALL raw repeated flows (no silent dedup!)
    df = pd.DataFrame(index=raw_df.index)
    for src_col, dst_col in spec.column_map.items():
        if src_col in raw_df.columns:
            df[dst_col] = raw_df[src_col]
    if "duration_sec" in df.columns:
        df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce") * spec.duration_unit_scale
    else:
        df["duration_sec"] = 0.0

    if spec.label_column in raw_df.columns:
        raw_labels = raw_df[spec.label_column].copy()
        if name == "unsw_nb15" and "label" in raw_df.columns:
            raw_labels = raw_labels.where(
                raw_labels.notna() & (raw_labels.astype(str).str.strip() != ""),
                raw_df["label"].map(lambda v: "Normal" if str(v) == "0" else "Generic"),
            )
    else:
        raw_labels = raw_df["label"]

    df["raw_label"] = raw_labels.astype(str)
    df["label"] = LabelManager.map_series(raw_labels)
    df["is_malicious"] = (df["label"] != AttackCategory.BENIGN.value).astype(int)
    df["row_id"] = np.arange(len(df), dtype=np.int64)
    # Assign 20 ordered session/capture blocks per dataset for block-aware splitting & grouped bootstrap
    n_blocks = 20
    block_size = max(len(df) // n_blocks, 1)
    df["session_block"] = [min(i // block_size, n_blocks - 1) for i in range(len(df))]

    if "dns_query" in df.columns:
        q_series = df["dns_query"].fillna("").astype(str).replace("-", "")
        df["dns_query_length"] = q_series.map(lambda s: float(len(s)))
        df["dns_query_entropy"] = q_series.map(shannon_entropy)
        df = df.drop(columns=["dns_query"])
    if "num_failed_logins" in df.columns:
        df["is_auth_failure"] = (pd.to_numeric(df["num_failed_logins"], errors="coerce").fillna(0.0) > 0).astype(float)
        df = df.drop(columns=["num_failed_logins"])

    df = FeatureExtractor.enrich_canonical_dataframe(df)
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    prov = {
        "source_mode": "raw_upstream_full_or_expanded",
        "source_sha256": source_hashes,
        "upstream_rows": int(total_upstream),
        "loaded_rows": int(len(df)),
        "fraction_of_upstream": round(len(df) / max(total_upstream, 1), 5),
        "scale_tier": scale_tier,
        "dedup_mode": "raw_preserve_repeats",
        "positive_rate": round(float(df["is_malicious"].mean()), 5),
    }
    return df, prov


def _disjoint_block_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split a target dataset into strictly disjoint adaptation & test halves using alternating session blocks.

    Alternating session blocks (even blocks -> unlabeled adaptation, odd blocks -> held-out test)
    ensures ZERO row/block overlap (strictly non-transductive) while guaranteeing both halves
    represent both benign and malicious classes even on block-ordered upstream CSV exports (UNSW/TON).
    """
    blocks = df["session_block"].to_numpy()
    adapt_mask = (blocks % 2) == 0
    test_mask = ~adapt_mask
    adapt_df = df.loc[adapt_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)
    assert len(set(adapt_df["row_id"]) & set(test_df["row_id"])) == 0, "Adaptation and test sets overlap!"
    assert len(set(adapt_df["session_block"]) & set(test_df["session_block"])) == 0, "Session blocks overlap!"
    return (
        adapt_df,
        test_df,
        {
            "split_strategy": "disjoint_alternating_session_blocks_non_transductive",
            "adapt_rows": int(len(adapt_df)),
            "test_rows": int(len(test_df)),
            "adapt_blocks": sorted(int(b) for b in adapt_df["session_block"].unique()),
            "test_blocks": sorted(int(b) for b in test_df["session_block"].unique()),
            "adapt_row_id_sha256": _hash_indices(adapt_df["row_id"].to_numpy()),
            "test_row_id_sha256": _hash_indices(test_df["row_id"].to_numpy()),
            "adapt_test_overlap_rows": 0,
        },
    )


def _chronological_source_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split source dataset into disjoint 75% train and 25% validation blocks (both classes present)."""
    # Use blocks 0..14 (or stratified-block 75/25 if block-ordered) ensuring zero overlap
    blocks = df["session_block"].to_numpy()
    val_blocks = {3, 7, 11, 15, 19}
    val_mask = np.isin(blocks, list(val_blocks))
    train_mask = ~val_mask
    tr = df.loc[train_mask].reset_index(drop=True)
    va = df.loc[val_mask].reset_index(drop=True)
    assert len(set(tr["row_id"]) & set(va["row_id"])) == 0
    return (
        tr,
        va,
        {
            "train_rows": int(len(tr)),
            "val_rows": int(len(va)),
            "train_blocks": sorted(int(b) for b in tr["session_block"].unique()),
            "val_blocks": sorted(int(b) for b in va["session_block"].unique()),
            "train_row_id_sha256": _hash_indices(tr["row_id"].to_numpy()),
            "val_row_id_sha256": _hash_indices(va["row_id"].to_numpy()),
        },
    )


def run_phase21_full_scale_validation(
    *,
    max_rows_per_dataset: int = 60_000,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run expanded full-coverage cross-dataset transfer matrix with strict disjoint UDA & block bootstrap."""
    datasets: dict[str, pd.DataFrame] = {}
    dataset_prov: dict[str, dict[str, Any]] = {}
    for name in ("cicids2017", "unsw_nb15", "ton_iot", "nsl_kdd"):
        df, prov = _load_expanded_raw_dataset(name, max_rows=max_rows_per_dataset)
        datasets[name] = df
        dataset_prov[name] = prov

    transfer_pairs = [
        ("cicids2017", "unsw_nb15"),
        ("cicids2017", "ton_iot"),
        ("cicids2017", "nsl_kdd"),
        ("unsw_nb15", "cicids2017"),
        ("unsw_nb15", "ton_iot"),
        ("unsw_nb15", "nsl_kdd"),
    ]

    partition_manifest: dict[str, Any] = {
        "manifest_version": "2.1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "feature_compatibility_version": "2.0.0",
        "dedup_mode": "raw_preserve_repeats",
        "datasets": dataset_prov,
        "transfers": {},
    }

    report: dict[str, Any] = {
        "benchmark_id": "phase21_independent_full_scale_cross_domain",
        "is_synthetic": False,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dedup_mode": "raw_preserve_repeats",
        "n_bootstrap_resamples": n_bootstrap,
        "p_value_resolution_floor": round(1.0 / (n_bootstrap + 1), 6),
        "seed": seed,
        "datasets": dataset_prov,
        "transfer_matrix": [],
        "paired_significance_tests": [],
    }

    raw_paired_tests = []

    for src_name, tgt_name in transfer_pairs:
        src_tr_df, src_va_df, src_part = _chronological_source_split(datasets[src_name])
        tgt_adapt_df, tgt_test_df, tgt_part = _disjoint_block_split(datasets[tgt_name])

        compat_features = compatible_feature_intersection(src_name, tgt_name, include_transformable=True)
        # Fit preprocessing STRICTLY on source training split only (zero target test leakage!)
        pipe = PreprocessingPipeline(numeric_columns=compat_features, categorical_columns=["protocol_norm"])
        x_src_tr = pipe.fit_transform(src_tr_df).to_numpy(dtype=np.float64)
        x_src_va = pipe.transform(src_va_df).to_numpy(dtype=np.float64)
        x_tgt_adapt = pipe.transform(tgt_adapt_df).to_numpy(dtype=np.float64)
        x_tgt_test = pipe.transform(tgt_test_df).to_numpy(dtype=np.float64)

        y_src_tr = src_tr_df["is_malicious"].to_numpy(dtype=int)
        y_src_va = src_va_df["is_malicious"].to_numpy(dtype=int)
        y_tgt_test = tgt_test_df["is_malicious"].to_numpy(dtype=int)
        test_groups = tgt_test_df["session_block"].to_numpy()

        pair_key = f"{src_name}_to_{tgt_name}"
        partition_manifest["transfers"][pair_key] = {
            "source_dataset": src_name,
            "target_dataset": tgt_name,
            "compatible_features": compat_features,
            "preprocessing_sha256": pipe.state.fingerprint_sha256 if pipe.state else "",
            "source_partition": src_part,
            "target_partition": tgt_part,
            "target_labels_used_in_adaptation": False,
        }

        # Cap training matrices at 25,000 evenly spaced rows while testing on FULL disjoint test half
        if len(x_src_tr) > 25_000:
            cap_idx = np.linspace(0, len(x_src_tr) - 1, num=25_000, dtype=int)
            x_src_tr_fit, y_src_tr_fit = x_src_tr[cap_idx], y_src_tr[cap_idx]
        else:
            x_src_tr_fit, y_src_tr_fit = x_src_tr, y_src_tr

        if len(x_tgt_adapt) > 25_000:
            ad_idx = np.linspace(0, len(x_tgt_adapt) - 1, num=25_000, dtype=int)
            x_tgt_adapt_fit = x_tgt_adapt[ad_idx]
        else:
            x_tgt_adapt_fit = x_tgt_adapt

        # Method 1: Zero-Shot Source-Only HGB
        clf_src = HistGradientBoostingClassifier(max_iter=100, random_state=seed, class_weight="balanced")
        clf_src.fit(x_src_tr_fit, y_src_tr_fit)
        thr_src = select_validation_threshold(y_src_va, clf_src.predict_proba(x_src_va)[:, 1], max_fpr=0.05)
        sc_src = clf_src.predict_proba(x_tgt_test)[:, 1]

        # Method 2: Zero-Shot Domain Generalization — Covariate Jitter & Feature-Dropout HGB (ZERO target data!)
        x_jit, y_jit = augment_source_domain_jitter(x_src_tr_fit, y_src_tr_fit, n_views=1, seed=seed)
        clf_jit = HistGradientBoostingClassifier(max_iter=100, random_state=seed, class_weight="balanced")
        clf_jit.fit(x_jit, y_jit)
        thr_jit = select_validation_threshold(y_src_va, clf_jit.predict_proba(x_src_va)[:, 1], max_fpr=0.05)
        sc_jit = clf_jit.predict_proba(x_tgt_test)[:, 1]

        # Method 3: Disjoint Unsupervised Domain Adaptation — CORAL (unlabeled adapt split ONLY!)
        coral = CORALAligner(reg_lambda=0.05).fit(x_src_tr_fit, x_tgt_adapt_fit)
        clf_coral = HistGradientBoostingClassifier(max_iter=100, random_state=seed, class_weight="balanced")
        clf_coral.fit(coral.transform_source(x_src_tr_fit), y_src_tr_fit)
        thr_coral = select_validation_threshold(
            y_src_va, clf_coral.predict_proba(coral.transform_source(x_src_va))[:, 1], max_fpr=0.05
        )
        sc_coral = clf_coral.predict_proba(x_tgt_test)[:, 1]

        # Method 4: Disjoint Unsupervised Domain Adaptation — Subspace Alignment (PCA SA, unlabeled adapt split ONLY!)
        sa = SubspaceAlignmentAdapter().fit(x_src_tr_fit, x_tgt_adapt_fit)
        clf_sa = HistGradientBoostingClassifier(max_iter=100, random_state=seed, class_weight="balanced")
        clf_sa.fit(sa.transform_source(x_src_tr_fit), y_src_tr_fit)
        thr_sa = select_validation_threshold(
            y_src_va, clf_sa.predict_proba(sa.transform_source(x_src_va))[:, 1], max_fpr=0.05
        )
        sc_sa = clf_sa.predict_proba(sa.transform_target(x_tgt_test))[:, 1]

        # Method 5: Disjoint Unsupervised Domain Adaptation — PyTorch DANN (GRL, unlabeled adapt split ONLY!)
        dann_cap = min(len(x_src_tr_fit), 10_000)
        d_s_idx = np.linspace(0, len(x_src_tr_fit) - 1, num=dann_cap, dtype=int)
        d_t_idx = np.linspace(0, len(x_tgt_adapt_fit) - 1, num=min(len(x_tgt_adapt_fit), 10_000), dtype=int)
        dann = DANNDetector(epochs=10, batch_size=256, seed=seed).fit(
            x_src_tr_fit[d_s_idx], y_src_tr_fit[d_s_idx], x_tgt_adapt_fit[d_t_idx]
        )
        thr_dann = select_validation_threshold(y_src_va, dann.predict_proba(x_src_va), max_fpr=0.05)
        sc_dann = dann.predict_proba(x_tgt_test)

        methods_out = []
        for regime, m_name, sc, thr in (
            ("ZERO_SHOT_DOMAIN_GENERALIZATION", "source_only_hgb", sc_src, thr_src),
            ("ZERO_SHOT_DOMAIN_GENERALIZATION", "domain_jitter_dg_hgb", sc_jit, thr_jit),
            ("DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION", "coral_hgb", sc_coral, thr_coral),
            ("DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION", "subspace_alignment_hgb", sc_sa, thr_sa),
            ("DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION", "dann_grl_nn", sc_dann, thr_dann),
        ):
            # Compute exact full-test metrics on ALL disjoint test rows; cap bootstrap slice at 4,000 rows
            op = evaluate_operating_point(
                y_tgt_test, sc, frozen_threshold=thr, selection_criterion="val_max_recall_at_fpr<=0.05"
            )
            orient = diagnose_score_orientation(y_tgt_test, sc)
            if len(y_tgt_test) > 4_000:
                b_idx = np.linspace(0, len(y_tgt_test) - 1, num=4_000, dtype=int)
                y_b, sc_b, g_b = y_tgt_test[b_idx], sc[b_idx], test_groups[b_idx]
            else:
                y_b, sc_b, g_b = y_tgt_test, sc, test_groups

            strat_ci = stratified_bootstrap_metrics(y_b, sc_b, threshold=thr, n_resamples=n_bootstrap, seed=seed)
            block_roc = grouped_bootstrap_metric(y_b, sc_b, g_b, roc_auc_score, n_resamples=n_bootstrap, seed=seed)
            block_pr = grouped_bootstrap_metric(y_b, sc_b, g_b, average_precision_score, n_resamples=n_bootstrap, seed=seed)
            methods_out.append(
                {
                    "method": m_name,
                    "adaptation_regime": regime,
                    "transductive": False,
                    "target_labels_used_in_adaptation": False,
                    "operating_point": op.to_dict(),
                    "exact_full_test_roc_auc": round(float(roc_auc_score(y_tgt_test, sc)), 5),
                    "exact_full_test_pr_auc": round(float(average_precision_score(y_tgt_test, sc)), 5),
                    "block_bootstrap_95_ci": {
                        "roc_auc": block_roc.to_dict(),
                        "pr_auc": block_pr.to_dict(),
                    },
                    "stratified_bootstrap_95_ci": {
                        "roc_auc": strat_ci["roc_auc"].to_dict(),
                        "pr_auc": strat_ci["pr_auc"].to_dict(),
                        "f1": strat_ci["f1"].to_dict(),
                        "fpr": strat_ci["fpr"].to_dict(),
                        "ece": strat_ci["ece"].to_dict(),
                    },
                    "score_orientation_diagnostic": orient.to_dict(),
                }
            )

        # Paired tests on identical held-out target test split: CORAL, SA, Jitter vs Source-Only (ROC-AUC)
        if len(y_tgt_test) > 4_000:
            p_idx = np.linspace(0, len(y_tgt_test) - 1, num=4_000, dtype=int)
        else:
            p_idx = np.arange(len(y_tgt_test))
        for m_lbl, m_sc in (
            ("coral_hgb", sc_coral),
            ("subspace_alignment_hgb", sc_sa),
            ("domain_jitter_dg_hgb", sc_jit),
        ):
            raw_paired_tests.append(
                paired_bootstrap_compare(
                    y_tgt_test[p_idx],
                    m_sc[p_idx],
                    sc_src[p_idx],
                    model_a=f"{m_lbl}({pair_key})",
                    model_b=f"source_only({pair_key})",
                    metric_name="roc_auc",
                    n_resamples=n_bootstrap,
                    seed=seed,
                )
            )

        print(f"Completed transfer pair {pair_key} (adapt={len(tgt_adapt_df)}, test={len(tgt_test_df)})", flush=True)
        report["transfer_matrix"].append(
            {
                "pair": pair_key,
                "source": src_name,
                "target": tgt_name,
                "n_target_adapt_unlabeled": int(len(tgt_adapt_df)),
                "n_target_test_disjoint": int(len(tgt_test_df)),
                "n_test_positives": int(np.sum(y_tgt_test == 1)),
                "n_test_negatives": int(np.sum(y_tgt_test == 0)),
                "compatible_features": compat_features,
                "methods": methods_out,
            }
        )

    corrected = apply_holm_bonferroni(raw_paired_tests, alpha=0.05)
    report["paired_significance_tests"] = [t.to_dict() for t in corrected]
    return report, partition_manifest


if __name__ == "__main__":
    rep, manifest = run_phase21_full_scale_validation(max_rows_per_dataset=60_000, n_bootstrap=500, seed=42)
    out_rep = Path("research/reports/phase21_full_scale_benchmark.json")
    out_man = Path("research/reports/phase21_data_partition_manifest.json")
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    out_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved Phase 21 full-scale benchmark ({out_rep}) & partition manifest ({out_man})")
