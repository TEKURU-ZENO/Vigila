"""Phase 31 Closure Extension Suite (100% Full 1,124,023 Real Flows — Zero Subsampling).

Covers ALL remaining Phase 31 computational coverage items identified in the pending audit:
  1. Validation-Only Post-Hoc Calibration Ablation (`none` vs `temperature` vs `platt` fitted strictly
     on source-validation data) across the 4 canonical directions.
  2. Duplicate-Sensitivity Ablation (`raw_preserve_repeats` vs `exact_duplicate_removed` training)
     evaluated on identical raw target test populations across the 4 canonical directions.
  3. XeNIDS Single-Source Contexts + `DT` & `MLP` Variants (all 12 directed pairs x {RF, ET, DT, MLP},
     complementing the 8 multi-source LODO contexts already in Track 1!).
  4. All 12 Directed Cross-Dataset Pairs (`src -> tgt | src != tgt` across CICIDS2017, UNSW-NB15,
     TON_IoT, NSL-KDD) for `hgb_source_only`, `logistic_regression`, `coral_hgb`, and `target_oracle`.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from backend.detection.domain_adaptation.ontology import compatible_feature_intersection
from backend.feature_engine.transformation.pipeline import PreprocessingPipeline
from research.evaluation.operating_points.thresholds import select_validation_threshold
from research.phase31.data_audit.population_accounting import CANONICAL_DIRECTIONS
from research.phase31.data_audit.source_inventory import (
    deterministic_disjoint_target_split,
    deterministic_source_split,
    load_full_raw_dataset,
)
from research.phase31.evaluation.calibration.posthoc import PlattScaler, TemperatureScaler
from research.phase31.evaluation.domain_adaptation.coral import FullRowCORAL
from research.phase31.evaluation.operational_metrics.metrics import compute_full_operational_metrics


def _dedup_mask(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Return boolean mask selecting first occurrence of each unique feature vector."""
    row_hashes = pd.util.hash_pandas_object(df[cols], index=False).to_numpy(dtype=np.uint64)
    _, first_idx = np.unique(row_hashes, return_index=True)
    mask = np.zeros(len(df), dtype=bool)
    mask[first_idx] = True
    return mask


def run_phase31_extension_closure(
    *,
    out_path: Path = Path("research/phase31/outputs/extension/phase31_closure_extensions.json"),
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    names = ["cicids2017", "unsw_nb15", "ton_iot", "nsl_kdd"]
    datasets: dict[str, pd.DataFrame] = {}
    splits_src: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    splits_tgt: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for name in names:
        df, _ = load_full_raw_dataset(name)
        datasets[name] = df
        splits_src[name] = deterministic_source_split(df)
        splits_tgt[name] = deterministic_disjoint_target_split(df)
        print(f"[P31-Ext] Loaded 100% of {name}: {len(df):,} rows", flush=True)

    calibration_results: list[dict[str, Any]] = []
    dedup_sensitivity_results: list[dict[str, Any]] = []
    xenids_single_source_results: list[dict[str, Any]] = []
    all_12_directions_results: list[dict[str, Any]] = []

    all_pairs = [(s, t) for s in names for t in names if s != t]
    for src, tgt in all_pairs:
        pair_key = f"{src}_to_{tgt}"
        src_tr, src_va = splits_src[src]
        tgt_ad, tgt_te = splits_tgt[tgt]
        compat = compatible_feature_intersection(src, tgt, include_transformable=True)

        pipe = PreprocessingPipeline(numeric_columns=compat, categorical_columns=["protocol_norm"])
        x_tr = pipe.fit_transform(src_tr).to_numpy(dtype=np.float32)
        x_va = pipe.transform(src_va).to_numpy(dtype=np.float32)
        x_ad = pipe.transform(tgt_ad).to_numpy(dtype=np.float32)
        x_te = pipe.transform(tgt_te).to_numpy(dtype=np.float32)

        y_tr = src_tr["is_malicious"].to_numpy(dtype=np.uint8)
        y_va = src_va["is_malicious"].to_numpy(dtype=np.uint8)
        y_ad_oracle = tgt_ad["is_malicious"].to_numpy(dtype=np.uint8)
        y_te = tgt_te["is_malicious"].to_numpy(dtype=np.uint8)

        # ---- 1. All-12-Directions Transfer Matrix (HGB, LogReg, CORAL, Target Oracle) ----
        hgb = HistGradientBoostingClassifier(max_iter=80, class_weight="balanced", random_state=seed).fit(x_tr, y_tr)
        hgb_va = hgb.predict_proba(x_va)[:, 1].astype(np.float32)
        hgb_te = hgb.predict_proba(x_te)[:, 1].astype(np.float32)
        hgb_thr = float(select_validation_threshold(y_va, hgb_va, max_fpr=0.05))

        lr = LogisticRegression(max_iter=200, class_weight="balanced", random_state=seed).fit(x_tr, y_tr)
        lr_va = lr.predict_proba(x_va)[:, 1].astype(np.float32)
        lr_te = lr.predict_proba(x_te)[:, 1].astype(np.float32)
        lr_thr = float(select_validation_threshold(y_va, lr_va, max_fpr=0.05))

        coral = FullRowCORAL(reg_lambda=0.05).fit(x_tr, x_ad)
        hgb_c = HistGradientBoostingClassifier(max_iter=80, class_weight="balanced", random_state=seed).fit(
            coral.transform_source(x_tr), y_tr
        )
        c_va = hgb_c.predict_proba(coral.transform_source(x_va))[:, 1].astype(np.float32)
        c_te = hgb_c.predict_proba(coral.transform_target(x_te))[:, 1].astype(np.float32)
        c_thr = float(select_validation_threshold(y_va, c_va, max_fpr=0.05))

        oracle = HistGradientBoostingClassifier(max_iter=80, class_weight="balanced", random_state=seed).fit(
            x_ad, y_ad_oracle
        )
        o_te = oracle.predict_proba(x_te)[:, 1].astype(np.float32)

        all_12_directions_results.append(
            {
                "pair": pair_key,
                "source": src,
                "target": tgt,
                "n_train": int(len(y_tr)),
                "n_adapt": int(len(x_ad)),
                "n_test": int(len(y_te)),
                "n_compatible_features": len(compat),
                "models": {
                    "hgb_source_only": compute_full_operational_metrics(y_te, hgb_te, threshold=hgb_thr),
                    "logistic_regression": compute_full_operational_metrics(y_te, lr_te, threshold=lr_thr),
                    "coral_hgb": compute_full_operational_metrics(y_te, c_te, threshold=c_thr),
                    "target_supervised_oracle_hgb": compute_full_operational_metrics(y_te, o_te, threshold=0.5),
                },
            }
        )

        # ---- 2. XeNIDS Single-Source Contexts (RF, ET, DT, MLP) across ALL 12 directed pairs ----
        xenids_models: dict[str, Any] = {
            "random_forest": RandomForestClassifier(
                n_estimators=40, max_depth=12, class_weight="balanced", random_state=seed, n_jobs=-1
            ),
            "extra_trees": ExtraTreesClassifier(
                n_estimators=40, max_depth=12, class_weight="balanced", random_state=seed, n_jobs=-1
            ),
            "decision_tree": DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=seed),
            "mlp": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=15, random_state=seed),
        }
        xenids_pair_metrics: dict[str, Any] = {}
        for mk, clf in xenids_models.items():
            clf.fit(x_tr, y_tr)
            va_s = clf.predict_proba(x_va)[:, 1].astype(np.float32)
            te_s = clf.predict_proba(x_te)[:, 1].astype(np.float32)
            thr = float(select_validation_threshold(y_va, va_s, max_fpr=0.05))
            xenids_pair_metrics[mk] = compute_full_operational_metrics(y_te, te_s, threshold=thr)
        xenids_single_source_results.append(
            {
                "context_id": f"xenids_single_{pair_key}",
                "source": src,
                "target": tgt,
                "reproduction_fidelity": "SCHEMA_ADAPTED_REPLICATION",
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "models": xenids_pair_metrics,
            }
        )

        # ---- 3 & 4. Validation-Side Calibration + Duplicate-Sensitivity on the 4 canonical directions ----
        if (src, tgt) in CANONICAL_DIRECTIONS:
            # 3. Calibration (strictly source-validation fitted — ZERO target labels!)
            temp = TemperatureScaler().fit(hgb_va, y_va)
            platt = PlattScaler().fit(hgb_va, y_va)
            hgb_te_temp = temp.transform(hgb_te)
            hgb_te_platt = platt.transform(hgb_te)
            thr_temp = float(select_validation_threshold(y_va, temp.transform(hgb_va), max_fpr=0.05))
            thr_platt = float(select_validation_threshold(y_va, platt.transform(hgb_va), max_fpr=0.05))

            c_temp = TemperatureScaler().fit(c_va, y_va)
            c_platt = PlattScaler().fit(c_va, y_va)
            c_te_temp = c_temp.transform(c_te)
            c_te_platt = c_platt.transform(c_te)
            c_thr_temp = float(select_validation_threshold(y_va, c_temp.transform(c_va), max_fpr=0.05))
            c_thr_platt = float(select_validation_threshold(y_va, c_platt.transform(c_va), max_fpr=0.05))

            calibration_results.append(
                {
                    "pair": pair_key,
                    "source_validation_only": True,
                    "target_labels_used": False,
                    "hgb_source_only": {
                        "none": compute_full_operational_metrics(y_te, hgb_te, threshold=hgb_thr),
                        "temperature_scaling": {
                            "temperature": round(temp.temperature, 4),
                            **compute_full_operational_metrics(y_te, hgb_te_temp, threshold=thr_temp),
                        },
                        "platt_scaling": compute_full_operational_metrics(y_te, hgb_te_platt, threshold=thr_platt),
                    },
                    "coral_hgb": {
                        "none": compute_full_operational_metrics(y_te, c_te, threshold=c_thr),
                        "temperature_scaling": {
                            "temperature": round(c_temp.temperature, 4),
                            **compute_full_operational_metrics(y_te, c_te_temp, threshold=c_thr_temp),
                        },
                        "platt_scaling": compute_full_operational_metrics(y_te, c_te_platt, threshold=c_thr_platt),
                    },
                }
            )

            # 4. Duplicate-Sensitivity Ablation: train on exact_duplicate_removed vs raw_preserve_repeats
            #    (evaluated on the EXACT SAME raw target test population!)
            keep_mask = _dedup_mask(src_tr, compat)
            x_tr_dedup = x_tr[keep_mask]
            y_tr_dedup = y_tr[keep_mask]
            hgb_dd = HistGradientBoostingClassifier(max_iter=80, class_weight="balanced", random_state=seed).fit(
                x_tr_dedup, y_tr_dedup
            )
            dd_va = hgb_dd.predict_proba(x_va)[:, 1].astype(np.float32)
            dd_te = hgb_dd.predict_proba(x_te)[:, 1].astype(np.float32)
            dd_thr = float(select_validation_threshold(y_va, dd_va, max_fpr=0.05))
            raw_m = compute_full_operational_metrics(y_te, hgb_te, threshold=hgb_thr)
            dd_m = compute_full_operational_metrics(y_te, dd_te, threshold=dd_thr)
            dedup_sensitivity_results.append(
                {
                    "pair": pair_key,
                    "source_train_raw_rows": int(len(y_tr)),
                    "source_train_dedup_rows": int(len(y_tr_dedup)),
                    "source_train_duplicates_removed": int(len(y_tr) - len(y_tr_dedup)),
                    "raw_malicious_prevalence": round(float(np.mean(y_tr)), 5),
                    "dedup_malicious_prevalence": round(float(np.mean(y_tr_dedup)), 5),
                    "target_test_raw_rows": int(len(y_te)),
                    "raw_preserve_repeats_metrics": raw_m,
                    "exact_duplicate_removed_metrics": dd_m,
                    "delta_dedup_minus_raw": {
                        "roc_auc": round(dd_m["roc_auc"] - raw_m["roc_auc"], 5),
                        "pr_auc": round(dd_m["pr_auc"] - raw_m["pr_auc"], 5),
                        "fpr": round(dd_m["fpr"] - raw_m["fpr"], 5),
                        "ece": round(dd_m["ece"] - raw_m["ece"], 5),
                    },
                }
            )

        print(f"[P31-Ext] Completed {pair_key} ({time.perf_counter() - t0:.1f}s elapsed)", flush=True)

    payload = {
        "schema": "vigilia.phase31.closure_extensions.v1",
        "is_synthetic": False,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "total_loaded_rows": sum(len(df) for df in datasets.values()),
        "total_directed_pairs": len(all_pairs),
        "validation_only_calibration_ablation": calibration_results,
        "duplicate_sensitivity_ablation": dedup_sensitivity_results,
        "xenids_single_source_replication": xenids_single_source_results,
        "all_12_directed_cross_dataset_matrix": all_12_directions_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    rep = run_phase31_extension_closure(seed=42)
    print(
        f"Phase 31 Closure Extensions COMPLETE in {rep['runtime_seconds']}s: "
        f"12 pairs, {len(rep['validation_only_calibration_ablation'])} calibration ablations, "
        f"{len(rep['duplicate_sensitivity_ablation'])} dedup ablations, "
        f"{len(rep['xenids_single_source_replication'])} XeNIDS single-source contexts."
    )
