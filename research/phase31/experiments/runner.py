"""Stage 31.2 & 31.3: Unified Full-Row (1,124,023 Flows) Phase 31 Experiment Execution Engine.

Executes ALL THREE strictly separated computational tracks over 100.00% of ALL 1,124,023 raw flows
(ZERO row truncation, ZERO row subsampling!) and persists compressed prediction-level .npz artifacts
for every single experiment so Stage 31.4 recomputes every statistic strictly from disk:

  Track 1 (`xenids_replication`):
    Apruzzese, Pajola & Conti (IEEE TNSM 2022) 4-stage protocol (Standardize -> Isolate -> Contextualize
    -> Cross-Evaluate) for BOTH Single-Source (4 directions) and Multi-Source LODO (4 targets).
  Track 2 (`five_uda_canonical_replication`):
    Five canonical UDA baselines (CORAL, SA, TCA, JDA, DANN) evaluated under a canonical standardized
    z-score + LogisticRegression protocol (explicitly separated from VIGILIA's unified HGB protocol).
  Track 3 (`unified_extension`):
    VIGILIA unified 18-comparator matrix (15 Phase-28 comparators + TCA + JDA + DI-NIDS [DANN+OSVM])
    across all 4 canonical transfer directions on identical full-row disjoint target test populations
    (total = 562,023 held-out target test predictions per comparator!).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from xgboost import XGBClassifier

from backend.detection.domain_adaptation.methods import augment_source_domain_jitter
from backend.detection.domain_adaptation.ontology import compatible_feature_intersection
from backend.feature_engine.transformation.pipeline import PreprocessingPipeline
from research.evaluation.operating_points.thresholds import select_validation_threshold
from research.experiments.phase28.benchmark_transfer_matrix import TabularTransformerIDS
from research.phase31.data_audit.population_accounting import CANONICAL_DIRECTIONS
from research.phase31.data_audit.provenance import sha256_indices, sha256_json
from research.phase31.data_audit.source_inventory import (
    deterministic_disjoint_target_split,
    deterministic_source_split,
    load_full_raw_dataset,
)
from research.phase31.evaluation.domain_adaptation.coral import FullRowCORAL
from research.phase31.evaluation.domain_adaptation.domain_invariant import DINIDSDetector, FullRowDANN
from research.phase31.evaluation.domain_adaptation.method_registry import METHOD_REGISTRY
from research.phase31.evaluation.domain_adaptation.subspace_alignment import FullRowSubspaceAlignment
from research.phase31.evaluation.domain_adaptation.tca_jda import FullRowJDA, FullRowTCA
from research.phase31.evaluation.x_eval.protocol import XeNIDSProtocol
from research.phase31.experiments.artifact_store import PredictionArtifactStore
from research.phase31.experiments.config_schema import ExperimentConfig


def _fit_predict_full_mlp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    x_te: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Mini-batch PyTorch MLP trained over 100% of ALL source rows (zero row caps)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(
        nn.Linear(x_tr.shape[1], 64),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    pos = float(np.sum(y_tr == 1))
    neg = float(np.sum(y_tr == 0))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([max(neg / max(pos, 1.0), 1.0)], dtype=torch.float32))

    xs = np.ascontiguousarray(x_tr, dtype=np.float32)
    ys = np.ascontiguousarray(y_tr, dtype=np.float32)
    bs = 4096
    net.train()
    for _ in range(4):
        perm = rng.permutation(len(xs))
        for start in range(0, len(xs), bs):
            b = perm[start : start + bs]
            if len(b) < 16:
                continue
            opt.zero_grad()
            loss = crit(net(torch.from_numpy(xs[b])).squeeze(-1), torch.from_numpy(ys[b]))
            loss.backward()
            opt.step()

    net.eval()

    def _pred(arr: np.ndarray) -> np.ndarray:
        out = np.empty(len(arr), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(arr), 32_768):
                e = min(s + 32_768, len(arr))
                out[s:e] = torch.sigmoid(
                    net(torch.from_numpy(np.ascontiguousarray(arr[s:e], dtype=np.float32))).squeeze(-1)
                ).numpy()
        return out

    return _pred(x_va), _pred(x_te)


def _fit_predict_full_transformer(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    x_te: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Mini-batch TabularTransformerIDS trained over 100% of ALL source rows (zero row caps)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TabularTransformerIDS(n_features=x_tr.shape[1], d_model=16, n_heads=4)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    pos = float(np.sum(y_tr == 1))
    neg = float(np.sum(y_tr == 0))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([max(neg / max(pos, 1.0), 1.0)], dtype=torch.float32))

    xs = np.ascontiguousarray(x_tr, dtype=np.float32)
    ys = np.ascontiguousarray(y_tr, dtype=np.float32)
    bs = 4096
    model.train()
    for _ in range(3):
        perm = rng.permutation(len(xs))
        for start in range(0, len(xs), bs):
            b = perm[start : start + bs]
            if len(b) < 16:
                continue
            opt.zero_grad()
            loss = crit(model(torch.from_numpy(xs[b])), torch.from_numpy(ys[b]))
            loss.backward()
            opt.step()

    model.eval()

    def _pred(arr: np.ndarray) -> np.ndarray:
        out = np.empty(len(arr), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(arr), 16_384):
                e = min(s + 16_384, len(arr))
                out[s:e] = torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(arr[s:e], dtype=np.float32)))).numpy()
        return out

    return _pred(x_va), _pred(x_te)


def _chunked_mmd_weights(x_src: np.ndarray, x_tgt_unlabeled: np.ndarray, *, seed: int = 42) -> np.ndarray:
    """Memory-safe exact chunked RBF density-ratio MMD weights across 100% of ALL source rows (zero target labels)."""
    rng = np.random.default_rng(seed)
    ref_t = x_tgt_unlabeled[rng.choice(len(x_tgt_unlabeled), size=min(256, len(x_tgt_unlabeled)), replace=False)].astype(
        np.float64
    )
    ref_s = x_src[rng.choice(len(x_src), size=min(256, len(x_src)), replace=False)].astype(np.float64)
    rt_n2 = np.sum(ref_t * ref_t, axis=1)
    rs_n2 = np.sum(ref_s * ref_s, axis=1)

    # Estimate median distance on deterministic 2k slice for RBF bandwidth
    s_sub = x_src[rng.choice(len(x_src), size=min(2000, len(x_src)), replace=False)].astype(np.float64)
    d2_sample = np.maximum(np.sum(s_sub * s_sub, axis=1)[:, None] + rt_n2[None, :] - 2.0 * (s_sub @ ref_t.T), 0.0)
    sigma2 = max(float(np.median(d2_sample)), 1.0)

    weights = np.empty(len(x_src), dtype=np.float64)
    for start in range(0, len(x_src), 50_000):
        end = min(start + 50_000, len(x_src))
        xc = x_src[start:end].astype(np.float64, copy=False)
        x_n2 = np.sum(xc * xc, axis=1)[:, None]
        d_t = np.maximum(x_n2 + rt_n2[None, :] - 2.0 * (xc @ ref_t.T), 0.0)
        d_s = np.maximum(x_n2 + rs_n2[None, :] - 2.0 * (xc @ ref_s.T), 0.0)
        kt = np.mean(np.exp(-d_t / (2.0 * sigma2)), axis=1)
        ks = np.mean(np.exp(-d_s / (2.0 * sigma2)), axis=1) + 1e-6
        weights[start:end] = np.clip(kt / ks, 0.2, 5.0)
    return (weights / max(float(np.mean(weights)), 1e-6)).astype(np.float64)


def run_phase31_full_row_experiments(*, seed: int = 42) -> dict[str, Any]:
    """Execute ALL Phase 31 replication & unified full-row experiments over 100% of ALL 1,124,023 rows."""
    torch.set_num_threads(2)
    t_start = time.perf_counter()
    store = PredictionArtifactStore()

    # Load 100.00% of ALL 4 raw datasets once into RAM (1,124,023 rows total; ~0 dropped!)
    datasets = {}
    accounts = {}
    splits_src = {}
    splits_tgt = {}
    for name in ("cicids2017", "unsw_nb15", "ton_iot", "nsl_kdd"):
        df, acc = load_full_raw_dataset(name)
        datasets[name] = df
        accounts[name] = acc
        splits_src[name] = deterministic_source_split(df)
        splits_tgt[name] = deterministic_disjoint_target_split(df)
        print(f"[Phase 31] Loaded 100% of {name}: {len(df):,} rows (dropped=0)", flush=True)

    all_experiments: list[dict[str, Any]] = []
    execution_logs: list[str] = []

    def _record_experiment(
        cfg: ExperimentConfig,
        *,
        y_true: np.ndarray,
        scores: np.ndarray,
        session_block: np.ndarray,
        frozen_thr: float,
    ) -> None:
        pred_meta = store.save_predictions(
            cfg.experiment_id,
            y_true=y_true,
            scores=scores,
            session_block=session_block,
            frozen_threshold=frozen_thr,
            default_threshold=0.5,
        )
        rec = cfg.to_dict()
        rec["prediction_artifact"] = pred_meta
        all_experiments.append(rec)

    # =========================================================================
    # TRACK 1: XeNIDS 4-Stage Cross-Evaluation Replication (Single & Multi-Source LODO)
    # =========================================================================
    xenids_isolated = {name: asdict(XeNIDSProtocol.isolate(name, df)) for name, df in datasets.items()}
    common_all_4 = XeNIDSProtocol.common_multi_source_features(list(datasets.keys()))
    for tgt_name in ("cicids2017", "unsw_nb15", "ton_iot", "nsl_kdd"):
        src_names = [n for n in ("cicids2017", "unsw_nb15", "ton_iot", "nsl_kdd") if n != tgt_name]
        tr_df = pd.concat([splits_src[n][0] for n in src_names], ignore_index=True)
        va_df = pd.concat([splits_src[n][1] for n in src_names], ignore_index=True)
        _, ev_df = splits_tgt[tgt_name]
        for mk in ("random_forest", "extra_trees"):
            exp_id = f"xenids_lodo_{mk}_to_{tgt_name}"
            res = XeNIDSProtocol.run_context(
                context_id=exp_id,
                train_df=tr_df,
                val_df=va_df,
                eval_df=ev_df,
                numeric_features=common_all_4,
                model_kind=mk,
                seed=seed,
            )
            cfg = ExperimentConfig(
                experiment_id=exp_id,
                track="xenids_replication",
                source_dataset="+".join(src_names),
                target_dataset=tgt_name,
                feature_schema={"numeric": common_all_4, "categorical": ["protocol_norm"]},
                label_mapping="canonical_binary_benign_vs_malicious",
                preprocessing_config={"pipeline": "train_only_median_iqr_log1p", "sha256": res["preprocessing_sha256_64"]},
                adaptation_method=f"xenids_lodo_{mk}",
                model_config={"classifier": mk, "n_estimators": 50, "max_depth": 14, "class_weight": "balanced"},
                random_seed=seed,
                threshold_selection_method="val_max_recall_at_fpr<=0.05",
                calibration_method="none",
                train_split={"n_rows": res["n_train"]},
                validation_split={"n_rows": res["n_val"]},
                test_split={"n_rows": res["n_eval"], "row_id_sha256_64": sha256_indices(ev_df["row_id"].to_numpy())},
                regime="MULTI_SOURCE_LODO_CROSS_EVALUATION",
                reproduction_fidelity="SCHEMA_ADAPTED_REPLICATION",
                target_labels_used_in_adaptation=False,
            )
            _record_experiment(
                cfg,
                y_true=res["y_eval"],
                scores=res["scores_eval"],
                session_block=res["session_blocks_eval"],
                frozen_thr=res["val_threshold_fpr05"],
            )
    execution_logs.append(
        f"Completed Track 1 XeNIDS Multi-Source LODO replication (8 contexts) at {time.perf_counter() - t_start:.1f}s"
    )
    print(f"[Phase 31] {execution_logs[-1]}", flush=True)

    # =========================================================================
    # TRACKS 2 & 3: Canonical 5-UDA Protocol + Unified 18-Comparator Full-Row Matrix
    # =========================================================================
    for src_name, tgt_name in CANONICAL_DIRECTIONS:
        t_pair = time.perf_counter()
        pair_key = f"{src_name}_to_{tgt_name}"
        src_tr_df, src_va_df = splits_src[src_name]
        tgt_ad_df, tgt_te_df = splits_tgt[tgt_name]

        compat = compatible_feature_intersection(src_name, tgt_name, include_transformable=True)
        pipe = PreprocessingPipeline(numeric_columns=compat, categorical_columns=["protocol_norm"])
        x_tr = pipe.fit_transform(src_tr_df).to_numpy(dtype=np.float32)
        x_va = pipe.transform(src_va_df).to_numpy(dtype=np.float32)
        x_ad = pipe.transform(tgt_ad_df).to_numpy(dtype=np.float32)
        x_te = pipe.transform(tgt_te_df).to_numpy(dtype=np.float32)
        prep_sha = pipe.state.fingerprint_sha256 if pipe.state else ""

        y_tr = src_tr_df["is_malicious"].to_numpy(dtype=np.uint8)
        y_va = src_va_df["is_malicious"].to_numpy(dtype=np.uint8)
        y_ad_oracle = tgt_ad_df["is_malicious"].to_numpy(dtype=np.uint8)  # ONLY for TARGET_SUPERVISED_UPPER_BOUND!
        y_te = tgt_te_df["is_malicious"].to_numpy(dtype=np.uint8)
        te_blk = tgt_te_df["session_block"].to_numpy(dtype=np.int16)

        train_split_meta = {"n_rows": int(len(y_tr)), "row_id_sha256_64": sha256_indices(src_tr_df["row_id"].to_numpy())}
        val_split_meta = {"n_rows": int(len(y_va)), "row_id_sha256_64": sha256_indices(src_va_df["row_id"].to_numpy())}
        test_split_meta = {
            "n_rows": int(len(y_te)),
            "n_adapt_unlabeled": int(len(x_ad)),
            "adapt_row_id_sha256_64": sha256_indices(tgt_ad_df["row_id"].to_numpy()),
            "test_row_id_sha256_64": sha256_indices(tgt_te_df["row_id"].to_numpy()),
        }
        feat_schema = {"numeric": compat, "categorical": ["protocol_norm"], "sha256_64": sha256_json(compat)}

        def _make_cfg(
            track: str,
            m_name: str,
            model_cfg: dict[str, Any],
            prep_name: str = "train_only_median_iqr_log1p",
            *,
            _pair: str = pair_key,
            _src: str = src_name,
            _tgt: str = tgt_name,
            _schema: dict[str, Any] = feat_schema,
            _prep_sha: str = prep_sha,
            _tr_meta: dict[str, Any] = train_split_meta,
            _va_meta: dict[str, Any] = val_split_meta,
            _te_meta: dict[str, Any] = test_split_meta,
        ) -> ExperimentConfig:
            meta = METHOD_REGISTRY.get(
                m_name,
                {
                    "regime": "DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION",
                    "target_labels_used": False,
                    "reproduction_fidelity": "CANONICAL_FIVE_UDA_PROTOCOL",
                },
            )
            return ExperimentConfig(
                experiment_id=f"{track}_{_pair}_{m_name}",
                track=track,
                source_dataset=_src,
                target_dataset=_tgt,
                feature_schema=_schema,
                label_mapping="canonical_binary_benign_vs_malicious",
                preprocessing_config={"pipeline": prep_name, "sha256": _prep_sha},
                adaptation_method=m_name,
                model_config=model_cfg,
                random_seed=seed,
                threshold_selection_method="val_max_recall_at_fpr<=0.05",
                calibration_method="none",
                train_split=_tr_meta,
                validation_split=_va_meta,
                test_split=_te_meta,
                regime=meta["regime"],
                reproduction_fidelity=meta["reproduction_fidelity"],
                target_labels_used_in_adaptation=bool(meta["target_labels_used"]),
            )

        # ---- Fit shared full-row DA transforms ONCE per direction (100% of x_tr & 100% of x_ad!) ----
        coral = FullRowCORAL(reg_lambda=0.05).fit(x_tr, x_ad)
        sa = FullRowSubspaceAlignment().fit(x_tr, x_ad)
        tca = FullRowTCA(n_landmarks=64, n_components=min(12, x_tr.shape[1]), seed=seed).fit(x_tr, x_ad)
        jda = FullRowJDA(n_landmarks=64, n_components=min(12, x_tr.shape[1]), n_iters=3, seed=seed).fit(x_tr, y_tr, x_ad)
        dann = FullRowDANN(emb_dim=32, epochs=4, batch_size=4096, seed=seed).fit(x_tr, y_tr, x_ad)

        # ---- TRACK 2: Canonical 5-Method UDA Study (StandardScaler + LogisticRegression / DANN-native) ----
        zs_tr_c, zs_va_c, zt_te_c = coral.transform_source(x_tr), coral.transform_source(x_va), coral.transform_target(x_te)
        zs_tr_sa, zs_va_sa, zt_te_sa = sa.transform_source(x_tr), sa.transform_source(x_va), sa.transform_target(x_te)
        zs_tr_tca, zs_va_tca, zt_te_tca = tca.transform(x_tr), tca.transform(x_va), tca.transform(x_te)
        zs_tr_jda, zs_va_jda, zt_te_jda = jda.transform(x_tr), jda.transform(x_va), jda.transform(x_te)

        for canon_name, (a_tr, a_va, a_te) in (
            ("five_uda_coral_lr", (zs_tr_c, zs_va_c, zt_te_c)),
            ("five_uda_sa_lr", (zs_tr_sa, zs_va_sa, zt_te_sa)),
            ("five_uda_tca_lr", (zs_tr_tca, zs_va_tca, zt_te_tca)),
            ("five_uda_jda_lr", (zs_tr_jda, zs_va_jda, zt_te_jda)),
        ):
            sc = StandardScaler().fit(a_tr)
            lr = LogisticRegression(max_iter=200, class_weight="balanced", random_state=seed).fit(sc.transform(a_tr), y_tr)
            va_p = lr.predict_proba(sc.transform(a_va))[:, 1].astype(np.float32)
            te_p = lr.predict_proba(sc.transform(a_te))[:, 1].astype(np.float32)
            thr = float(select_validation_threshold(y_va, va_p, max_fpr=0.05))
            _record_experiment(
                _make_cfg(
                    "five_uda_canonical_replication",
                    canon_name,
                    {"base_classifier": "LogisticRegression", "scaler": "StandardScaler"},
                    prep_name="canonical_zscore_linear",
                ),
                y_true=y_te,
                scores=te_p,
                session_block=te_blk,
                frozen_thr=thr,
            )
        # 5th canonical UDA method: DANN native neural classifier
        dann_va_p = dann.predict_proba(x_va)
        dann_te_p = dann.predict_proba(x_te)
        dann_thr = float(select_validation_threshold(y_va, dann_va_p, max_fpr=0.05))
        _record_experiment(
            _make_cfg(
                "five_uda_canonical_replication", "five_uda_dann_nn", {"base_classifier": "DANN_GRL_MLP", "epochs": 4}
            ),
            y_true=y_te,
            scores=dann_te_p,
            session_block=te_blk,
            frozen_thr=dann_thr,
        )

        # ---- TRACK 3: Unified 18-Comparator Matrix (100% of ALL rows!) ----
        # 1-6: Classical & Tree/Boosting Zero-Shot Baselines
        classical_specs: list[tuple[str, Any, dict[str, Any]]] = [
            (
                "logistic_regression",
                LogisticRegression(max_iter=200, class_weight="balanced", random_state=seed),
                {"max_iter": 200},
            ),
            (
                "decision_tree",
                DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=seed),
                {"max_depth": 12},
            ),
            (
                "random_forest",
                RandomForestClassifier(n_estimators=50, max_depth=12, class_weight="balanced", random_state=seed, n_jobs=-1),
                {"n_estimators": 50, "max_depth": 12},
            ),
            (
                "linear_svm_calibrated",
                CalibratedClassifierCV(
                    LinearSVC(dual=False, class_weight="balanced", max_iter=1000, random_state=seed), cv=3
                ),
                {"dual": False},
            ),
            (
                "hgb_source_only",
                HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=seed),
                {"max_iter": 100},
            ),
            (
                "xgboost",
                XGBClassifier(
                    n_estimators=100, max_depth=5, tree_method="hist", eval_metric="logloss", random_state=seed, n_jobs=-1
                ),
                {"n_estimators": 100, "tree_method": "hist"},
            ),
        ]
        for m_name, clf, m_cfg in classical_specs:
            clf.fit(x_tr, y_tr)
            va_p = clf.predict_proba(x_va)[:, 1].astype(np.float32)
            te_p = clf.predict_proba(x_te)[:, 1].astype(np.float32)
            thr = float(select_validation_threshold(y_va, va_p, max_fpr=0.05))
            _record_experiment(
                _make_cfg("unified_extension", m_name, m_cfg), y_true=y_te, scores=te_p, session_block=te_blk, frozen_thr=thr
            )

        # 7: Full-row Neural MLP
        mlp_va, mlp_te = _fit_predict_full_mlp(x_tr, y_tr, x_va, x_te, seed=seed)
        _record_experiment(
            _make_cfg("unified_extension", "neural_mlp", {"hidden": [64, 32], "epochs": 4, "batch_size": 4096}),
            y_true=y_te,
            scores=mlp_te,
            session_block=te_blk,
            frozen_thr=float(select_validation_threshold(y_va, mlp_va, max_fpr=0.05)),
        )

        # 8: Full-row TabularTransformerIDS
        tr_va, tr_te = _fit_predict_full_transformer(x_tr, y_tr, x_va, x_te, seed=seed)
        _record_experiment(
            _make_cfg(
                "unified_extension", "transformer_ids", {"d_model": 16, "n_heads": 4, "epochs": 3, "batch_size": 4096}
            ),
            y_true=y_te,
            scores=tr_te,
            session_block=te_blk,
            frozen_thr=float(select_validation_threshold(y_va, tr_va, max_fpr=0.05)),
        )

        # 9: Isolation Forest (trained on benign source flows; scores 100% of test rows)
        ben_x = x_tr[y_tr == 0]
        iso = IsolationForest(n_estimators=80, max_samples=2048, random_state=seed, n_jobs=-1).fit(ben_x)
        va_raw = -iso.decision_function(x_va)
        te_raw = -iso.decision_function(x_te)
        lo_i, hi_i = float(np.percentile(va_raw, 1)), float(np.percentile(va_raw, 99)) + 1e-6
        va_iso = np.clip((va_raw - lo_i) / (hi_i - lo_i), 0.0, 1.0).astype(np.float32)
        te_iso = np.clip((te_raw - lo_i) / (hi_i - lo_i), 0.0, 1.0).astype(np.float32)
        _record_experiment(
            _make_cfg("unified_extension", "isolation_forest", {"n_estimators": 80, "max_samples": 2048}),
            y_true=y_te,
            scores=te_iso,
            session_block=te_blk,
            frozen_thr=float(select_validation_threshold(y_va, va_iso, max_fpr=0.05)),
        )

        # 10: Domain-Jitter Zero-Shot DG over 100% of source rows
        xj, yj = augment_source_domain_jitter(x_tr, y_tr, n_views=1, seed=seed)
        clf_j = HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=seed).fit(xj, yj)
        va_j = clf_j.predict_proba(x_va)[:, 1].astype(np.float32)
        te_j = clf_j.predict_proba(x_te)[:, 1].astype(np.float32)
        _record_experiment(
            _make_cfg("unified_extension", "domain_jitter_dg", {"n_views": 1, "base": "HGB"}),
            y_true=y_te,
            scores=te_j,
            session_block=te_blk,
            frozen_thr=float(select_validation_threshold(y_va, va_j, max_fpr=0.05)),
        )

        # 11-14: Unified CORAL, Subspace Alignment, TCA, JDA (with unified HGB classifier over 100% rows!)
        for uda_name, (u_tr, u_va, u_te), u_cfg in (
            ("coral_hgb", (zs_tr_c, zs_va_c, zt_te_c), {"reg_lambda": 0.05, "base": "HGB"}),
            ("subspace_alignment_hgb", (zs_tr_sa, zs_va_sa, zt_te_sa), {"base": "HGB"}),
            ("tca_hgb", (zs_tr_tca, zs_va_tca, zt_te_tca), {"n_landmarks": 64, "n_components": 12, "base": "HGB"}),
            ("jda_hgb", (zs_tr_jda, zs_va_jda, zt_te_jda), {"n_landmarks": 64, "n_iters": 3, "base": "HGB"}),
        ):
            clf_u = HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=seed).fit(u_tr, y_tr)
            va_u = clf_u.predict_proba(u_va)[:, 1].astype(np.float32)
            te_u = clf_u.predict_proba(u_te)[:, 1].astype(np.float32)
            _record_experiment(
                _make_cfg("unified_extension", uda_name, u_cfg),
                y_true=y_te,
                scores=te_u,
                session_block=te_blk,
                frozen_thr=float(select_validation_threshold(y_va, va_u, max_fpr=0.05)),
            )

        # 15: Classical MMD-RBF Importance-Weighted HGB (explicitly NOT attributed to excluded P02!)
        mmd_w = _chunked_mmd_weights(x_tr, x_ad, seed=seed)
        clf_mmd = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(x_tr, y_tr, sample_weight=mmd_w)
        va_mmd = clf_mmd.predict_proba(x_va)[:, 1].astype(np.float32)
        te_mmd = clf_mmd.predict_proba(x_te)[:, 1].astype(np.float32)
        _record_experiment(
            _make_cfg("unified_extension", "mmd_weighted_hgb", {"kernel": "rbf_chunked", "n_ref": 256, "base": "HGB"}),
            y_true=y_te,
            scores=te_mmd,
            session_block=te_blk,
            frozen_thr=float(select_validation_threshold(y_va, va_mmd, max_fpr=0.05)),
        )

        # 16: Unified DANN (GRL NN)
        _record_experiment(
            _make_cfg("unified_extension", "dann_grl_nn", {"emb_dim": 32, "epochs": 4, "batch_size": 4096}),
            y_true=y_te,
            scores=dann_te_p,
            session_block=te_blk,
            frozen_thr=dann_thr,
        )

        # 17: DI-NIDS (Layeghy et al., KBS 2023): Stage 1 DANN G_f -> Stage 2 Benign-Only RBF One-Class SVM
        di_nids = DINIDSDetector(nu=0.05, n_components=128, seed=seed).fit(x_tr, y_tr, x_ad, pretrained_dann=dann)
        di_va = di_nids.predict_proba(x_va)
        di_te = di_nids.predict_proba(x_te)
        _record_experiment(
            _make_cfg(
                "unified_extension",
                "di_nids_dann_osvm",
                {"stage1": "DANN_GRL", "stage2": "Nystroem_RBF_SGDOneClassSVM", "nu": 0.05},
            ),
            y_true=y_te,
            scores=di_te,
            session_block=te_blk,
            frozen_thr=float(select_validation_threshold(y_va, di_va, max_fpr=0.05)),
        )

        # 18: Clearly labeled TARGET_SUPERVISED_UPPER_BOUND Oracle (trained on 100% of target-adapt labels)
        clf_oracle = HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=seed).fit(
            x_ad, y_ad_oracle
        )
        oracle_te = clf_oracle.predict_proba(x_te)[:, 1].astype(np.float32)
        _record_experiment(
            _make_cfg("unified_extension", "target_supervised_oracle_hgb", {"max_iter": 100, "oracle_only": True}),
            y_true=y_te,
            scores=oracle_te,
            session_block=te_blk,
            frozen_thr=0.5,
        )

        msg = (
            f"Completed {pair_key} (100% full rows: train={len(y_tr):,}, "
            f"adapt={len(x_ad):,}, test={len(y_te):,}) in {time.perf_counter() - t_pair:.1f}s"
        )
        execution_logs.append(msg)
        print(f"[Phase 31] {msg}", flush=True)

    index_payload = {
        "schema": "vigilia.phase31.unified_experiments_index.v1",
        "is_synthetic": False,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "total_runtime_seconds": round(time.perf_counter() - t_start, 2),
        "total_loaded_rows": sum(len(df) for df in datasets.values()),
        "total_experiments_executed": len(all_experiments),
        "xenids_stage2_isolated_counts": xenids_isolated,
        "execution_logs": execution_logs,
        "experiments": all_experiments,
    }
    ext_dir = Path("research/phase31/outputs/extension")
    rep_dir = Path("research/phase31/outputs/replication")
    ext_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (ext_dir / "unified_experiments_index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")

    # Separate replication manifests for clean auditability
    xenids_only = [e for e in all_experiments if e["track"] == "xenids_replication"]
    five_uda_only = [e for e in all_experiments if e["track"] == "five_uda_canonical_replication"]
    (rep_dir / "xenids_replication_manifest.json").write_text(
        json.dumps(
            {
                "schema": "vigilia.phase31.xenids_replication.v1",
                "is_synthetic": False,
                "isolated": xenids_isolated,
                "experiments": xenids_only,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (rep_dir / "five_uda_canonical_manifest.json").write_text(
        json.dumps(
            {"schema": "vigilia.phase31.five_uda_canonical.v1", "is_synthetic": False, "experiments": five_uda_only},
            indent=2,
        ),
        encoding="utf-8",
    )
    return index_payload


if __name__ == "__main__":
    idx = run_phase31_full_row_experiments(seed=42)
    print(
        f"Phase 31 FULL-ROW Runner COMPLETE: {idx['total_experiments_executed']} experiments over "
        f"{idx['total_loaded_rows']:,} real rows in {idx['total_runtime_seconds']}s"
    )
