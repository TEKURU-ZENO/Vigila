"""Stage 31.2: XeNIDS 4-Stage Cross-Evaluation Protocol (Apruzzese, Pajola & Conti, IEEE TNSM 2022).

Faithfully implements the 4 published XeNIDS stages:
  1. Standardize  — Harmonize heterogeneous captures into a common flow feature schema & sanitize Inf/NaN.
  2. Isolate      — Explicitly separate benign (N) and malicious (M) populations per dataset.
  3. Contextualize — Build both Single-Source (D_src -> D_tgt) and Multi-Source LODO (U_{j!=k} D_j -> D_k)
                     cross-evaluation training (T) and foreign evaluation (V) contexts.
  4. Cross-Evaluate — Train Random Forest & Extra Trees on T (validation-frozen threshold) and evaluate on V.

Explicitly declared `reproduction_fidelity = "SCHEMA_ADAPTED_REPLICATION"` because VIGILIA evaluates
its 4 full-row raw captures (1,124,023 flows) rather than XeNIDS's 6 original NetFlow captures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from backend.detection.domain_adaptation.ontology import compatible_feature_intersection
from backend.feature_engine.transformation.pipeline import PreprocessingPipeline
from research.evaluation.operating_points.thresholds import select_validation_threshold


@dataclass(frozen=True, slots=True)
class IsolatedDataset:
    """XeNIDS Stage 2 output: strictly separated benign (N) and malicious (M) sets."""

    name: str
    benign_count: int
    malicious_count: int
    total_count: int


class XeNIDSProtocol:
    """4-stage XeNIDS cross-evaluation framework over 100% of VIGILIA's raw flows."""

    citation = "Apruzzese, Pajola & Conti (IEEE TNSM 2022, DOI 10.1109/TNSM.2022.3157344)"
    reproduction_fidelity = "SCHEMA_ADAPTED_REPLICATION"

    @staticmethod
    def isolate(name: str, df: pd.DataFrame) -> IsolatedDataset:
        """Stage 2 (Isolate): Audit exact benign (N) and malicious (M) partitions."""
        n_mal = int(df["is_malicious"].sum())
        n_tot = int(len(df))
        return IsolatedDataset(name=name, benign_count=n_tot - n_mal, malicious_count=n_mal, total_count=n_tot)

    @staticmethod
    def common_multi_source_features(dataset_names: list[str]) -> list[str]:
        """Stage 1 (Standardize): Intersection of compatible numeric features across all datasets in context."""
        common: set[str] | None = None
        for i in range(len(dataset_names)):
            for j in range(i + 1, len(dataset_names)):
                pair = set(compatible_feature_intersection(dataset_names[i], dataset_names[j], include_transformable=True))
                common = pair if common is None else common.intersection(pair)
        return sorted(common or set())

    @staticmethod
    def run_context(
        *,
        context_id: str,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        eval_df: pd.DataFrame,
        numeric_features: list[str],
        model_kind: str = "random_forest",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Stages 1, 3, 4: Fit train-only preprocessing + XeNIDS classifier on T and return full V predictions."""
        pipe = PreprocessingPipeline(numeric_columns=numeric_features, categorical_columns=["protocol_norm"])
        x_tr = pipe.fit_transform(train_df).to_numpy(dtype=np.float32)
        x_va = pipe.transform(val_df).to_numpy(dtype=np.float32)
        x_ev = pipe.transform(eval_df).to_numpy(dtype=np.float32)

        y_tr = train_df["is_malicious"].to_numpy(dtype=np.uint8)
        y_va = val_df["is_malicious"].to_numpy(dtype=np.uint8)
        y_ev = eval_df["is_malicious"].to_numpy(dtype=np.uint8)

        if model_kind == "extra_trees":
            clf = ExtraTreesClassifier(
                n_estimators=50,
                max_depth=14,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )
        else:
            clf = RandomForestClassifier(
                n_estimators=50,
                max_depth=14,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )

        clf.fit(x_tr, y_tr)
        va_scores = clf.predict_proba(x_va)[:, 1].astype(np.float32)
        ev_scores = clf.predict_proba(x_ev)[:, 1].astype(np.float32)
        thr_val = float(select_validation_threshold(y_va, va_scores, max_fpr=0.05))
        return {
            "context_id": context_id,
            "model_kind": model_kind,
            "numeric_features": numeric_features,
            "preprocessing_sha256_64": pipe.state.fingerprint_sha256 if pipe.state else "",
            "n_train": int(len(y_tr)),
            "n_val": int(len(y_va)),
            "n_eval": int(len(y_ev)),
            "val_threshold_fpr05": thr_val,
            "default_threshold_05": 0.5,
            "y_eval": y_ev,
            "scores_eval": ev_scores,
            "session_blocks_eval": eval_df["session_block"].to_numpy(dtype=np.int16),
        }
