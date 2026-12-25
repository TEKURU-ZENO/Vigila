"""Anti-leakage DataSplitManager implementing all 4 EVALUATION_PROTOCOL.md regimes."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from backend.api.schemas.common import AttackCategory
from backend.feature_engine.extraction.extractor import (
    CANONICAL_CATEGORICAL_FEATURES,
    CANONICAL_NUMERIC_FEATURES,
)
from backend.feature_engine.validation.validator import DataValidator, LeakageAuditReport

DEFAULT_MODEL_FEATURES: list[str] = [
    *CANONICAL_NUMERIC_FEATURES,
    *CANONICAL_CATEGORICAL_FEATURES,
]


@dataclass(slots=True)
class DatasetSplit:
    """Container holding leak-audited train, validation, and test DataFrames."""

    regime: str
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    feature_columns: list[str]
    leakage_audit: LeakageAuditReport
    description: str = ""


class DataSplitManager:
    """Produces scientifically valid splits across all 4 required evaluation regimes."""

    @staticmethod
    def temporal_split(
        df: pd.DataFrame,
        *,
        train_ratio: float = 0.65,
        val_ratio: float = 0.15,
        embargo_seconds: float = 60.0,
        feature_columns: list[str] | None = None,
    ) -> DatasetSplit:
        """Regime 1: Chronological split with strict embargo gaps (never random row-splitting)."""
        if not (
            0.1 < train_ratio < 0.9 and 0.05 <= val_ratio < 0.5 and train_ratio + val_ratio < 0.95
        ):
            raise ValueError("Invalid train_ratio / val_ratio configuration.")

        ordered = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        ts = pd.to_datetime(ordered["timestamp"], utc=True)
        n = len(ordered)
        train_end_idx = int(n * train_ratio)
        train_df = ordered.iloc[:train_end_idx].copy()

        train_max_ts = ts.iloc[train_end_idx - 1]
        embargo_delta = pd.Timedelta(seconds=embargo_seconds)

        after_train = ordered[ts >= train_max_ts + embargo_delta].reset_index(drop=True)
        if len(after_train) < 4:
            raise ValueError("Embargo gap leaves insufficient rows for validation and test splits.")

        val_share_of_rem = val_ratio / (1.0 - train_ratio)
        val_end_idx = max(1, int(len(after_train) * val_share_of_rem))
        val_df = after_train.iloc[:val_end_idx].copy()

        val_ts = pd.to_datetime(after_train["timestamp"], utc=True)
        val_max_ts = val_ts.iloc[val_end_idx - 1]
        test_df = after_train[val_ts >= val_max_ts + embargo_delta].copy().reset_index(drop=True)
        if test_df.empty:
            raise ValueError(
                "Embargo gap leaves empty test split; reduce embargo_seconds or add data."
            )

        feats = feature_columns or DEFAULT_MODEL_FEATURES
        audit = DataValidator.audit_splits(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            feature_columns=feats,
            timestamp_column="timestamp",
            min_embargo_seconds=embargo_seconds,
            require_temporal_order=True,
        )
        return DatasetSplit(
            regime="in_distribution_temporal",
            train=train_df.reset_index(drop=True),
            val=val_df.reset_index(drop=True),
            test=test_df.reset_index(drop=True),
            feature_columns=feats,
            leakage_audit=audit,
            description=f"Chronological split ({train_ratio:.0%}/{val_ratio:.0%}) with {embargo_seconds}s embargo.",
        )

    @staticmethod
    def scenario_holdout_split(
        df: pd.DataFrame,
        *,
        val_scenarios: list[str],
        test_scenarios: list[str],
        feature_columns: list[str] | None = None,
    ) -> DatasetSplit:
        """Regime 2: Hold out complete capture days or attack scenarios."""
        if "scenario" not in df.columns:
            raise ValueError("DataFrame must include a 'scenario' column for scenario holdout.")
        val_set = set(val_scenarios)
        test_set = set(test_scenarios)
        if val_set & test_set:
            raise ValueError("val_scenarios and test_scenarios must be disjoint.")

        val_df = df[df["scenario"].isin(val_set)].copy().reset_index(drop=True)
        test_df = df[df["scenario"].isin(test_set)].copy().reset_index(drop=True)
        train_df = df[~df["scenario"].isin(val_set | test_set)].copy().reset_index(drop=True)

        feats = feature_columns or DEFAULT_MODEL_FEATURES
        audit = DataValidator.audit_splits(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            feature_columns=feats,
            timestamp_column="timestamp",
            require_temporal_order=False,
        )
        return DatasetSplit(
            regime="cross_time_scenario_holdout",
            train=train_df,
            val=val_df,
            test=test_df,
            feature_columns=feats,
            leakage_audit=audit,
            description=f"Scenario holdout (val={sorted(val_set)}, test={sorted(test_set)}).",
        )

    @staticmethod
    def cross_dataset_split(
        source_df: pd.DataFrame,
        target_df: pd.DataFrame,
        *,
        source_val_ratio: float = 0.2,
        embargo_seconds: float = 60.0,
        feature_columns: list[str] | None = None,
    ) -> DatasetSplit:
        """Regime 3 (R1): Train/val chronologically on Dataset A, evaluate zero-shot on Dataset B."""
        ordered_src = source_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        src_ts = pd.to_datetime(ordered_src["timestamp"], utc=True)
        split_idx = int(len(ordered_src) * (1.0 - source_val_ratio))
        train_df = ordered_src.iloc[:split_idx].copy().reset_index(drop=True)

        cutoff = src_ts.iloc[split_idx - 1] + pd.Timedelta(seconds=embargo_seconds)
        val_df = ordered_src[src_ts >= cutoff].copy().reset_index(drop=True)
        test_df = target_df.sort_values("timestamp", kind="mergesort").copy().reset_index(drop=True)

        feats = feature_columns or DEFAULT_MODEL_FEATURES
        audit = DataValidator.audit_splits(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            feature_columns=feats,
            timestamp_column="timestamp",
            require_temporal_order=False,
        )
        return DatasetSplit(
            regime="cross_dataset_domain_shift",
            train=train_df,
            val=val_df,
            test=test_df,
            feature_columns=feats,
            leakage_audit=audit,
            description="Cross-dataset zero-shot domain transfer over canonical flow features.",
        )

    @staticmethod
    def leave_one_attack_out_split(
        df: pd.DataFrame,
        *,
        held_out_attack: AttackCategory,
        embargo_seconds: float = 60.0,
        feature_columns: list[str] | None = None,
    ) -> DatasetSplit:
        """Regime 4 (LOAO): Exclude an entire attack class from train/val to test unseen detection."""
        if held_out_attack == AttackCategory.BENIGN:
            raise ValueError("Cannot hold out BENIGN as the unseen attack category.")

        unseen_mask = df["label"] == held_out_attack.value
        unseen_df = df[unseen_mask].copy()
        known_df = (
            df[~unseen_mask].sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        )
        if unseen_df.empty:
            raise ValueError(
                f"Held-out attack category '{held_out_attack.value}' not found in dataset."
            )

        base = DataSplitManager.temporal_split(
            known_df,
            train_ratio=0.65,
            val_ratio=0.15,
            embargo_seconds=embargo_seconds,
            feature_columns=feature_columns,
        )
        test_combined = (
            pd.concat([base.test, unseen_df], ignore_index=True)
            .sort_values("timestamp", kind="mergesort")
            .reset_index(drop=True)
        )
        feats = feature_columns or DEFAULT_MODEL_FEATURES
        audit = DataValidator.audit_splits(
            train_df=base.train,
            val_df=base.val,
            test_df=test_combined,
            feature_columns=feats,
            timestamp_column="timestamp",
            require_temporal_order=False,
        )
        return DatasetSplit(
            regime="leave_one_attack_out",
            train=base.train,
            val=base.val,
            test=test_combined,
            feature_columns=feats,
            leakage_audit=audit,
            description=f"LOAO split holding out unseen attack class '{held_out_attack.value}'.",
        )
