"""DataValidator, DataQualityMonitor, and automated Anti-Leakage Auditor (EVALUATION_PROTOCOL.md)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# Raw environment/session identifiers that MUST NOT enter ML feature matrices (R1 / ADR-005).
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "src_ip",
        "dst_ip",
        "source_ip",
        "destination_ip",
        "ip_src",
        "ip_dst",
        "flow_id",
        "event_id",
        "source_event_id",
        "mac",
        "src_mac",
        "dst_mac",
        "hostname",
        "host_id",
        "username",
        "capture_file",
        "label",
        "raw_label",
        "is_malicious",
        "timestamp",
    }
)


@dataclass(slots=True)
class DataQualityReport:
    """Summary of dataset hygiene, missing/Inf stats, duplicates, and class balance."""

    total_rows: int
    total_columns: int
    missing_values_before: int
    infinite_values_before: int
    duplicate_rows_removed: int
    rows_after_cleaning: int
    class_distribution: dict[str, int] = field(default_factory=dict)
    class_distribution_before: dict[str, int] = field(default_factory=dict)
    dedup_mode: str = "exact_feature_dedup"
    dedup_key_columns: list[str] = field(default_factory=list)
    label_shift_detected: bool = False
    imbalance_ratio: float | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class LeakageAuditReport:
    """Automated verification of anti-leakage invariants across train/val/test splits."""

    passed: bool
    exact_overlap_train_val: int = 0
    exact_overlap_train_test: int = 0
    exact_overlap_val_test: int = 0
    temporal_monotonicity_ok: bool = True
    embargo_gap_seconds_observed: float | None = None
    forbidden_feature_columns_found: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)


class DataValidator:
    """Cleans tabular telemetry/datasets and enforces quality & anti-leakage guarantees."""

    @staticmethod
    def clean_dataframe(
        df: pd.DataFrame,
        *,
        numeric_columns: list[str],
        label_column: str | None = "label",
        deduplicate: bool = True,
        dedup_subset: list[str] | None = None,
    ) -> tuple[pd.DataFrame, DataQualityReport]:
        """Replace +/-Inf with NaN, inspect missing values, drop exact duplicates, report balance."""
        cleaned = df.copy()
        total_before = len(cleaned)
        inf_count = 0
        missing_before = int(cleaned.isna().sum().sum())

        for col in numeric_columns:
            if col not in cleaned.columns:
                continue
            series = pd.to_numeric(cleaned[col], errors="coerce")
            is_inf = np.isinf(series.to_numpy(dtype=float, na_value=np.nan))
            inf_count += int(is_inf.sum())
            cleaned[col] = series.replace([np.inf, -np.inf], np.nan)

        class_dist_before: dict[str, int] = {}
        if label_column and label_column in cleaned.columns and len(cleaned) > 0:
            before_counts = cleaned[label_column].value_counts()
            class_dist_before = {str(k): int(v) for k, v in before_counts.items()}

        dup_removed = 0
        dedup_mode = "exact_feature_dedup" if deduplicate else "raw_preserve_repeats"
        dedup_key_used: list[str] = []
        if deduplicate and len(cleaned) > 0:
            subset = dedup_subset or [c for c in cleaned.columns if c not in {"event_id", "flow_id"}]
            dedup_key_used = [c for c in subset if c in cleaned.columns]
            before_dedup = len(cleaned)
            cleaned = cleaned.drop_duplicates(subset=dedup_key_used, keep="first").reset_index(drop=True)
            dup_removed = before_dedup - len(cleaned)

        class_dist: dict[str, int] = {}
        imbalance_ratio: float | None = None
        warnings: list[str] = []
        label_shift_detected = False

        if label_column and label_column in cleaned.columns and len(cleaned) > 0:
            counts = cleaned[label_column].value_counts()
            class_dist = {str(k): int(v) for k, v in counts.items()}
            if class_dist_before:
                if set(class_dist_before.keys()) != set(class_dist.keys()):
                    label_shift_detected = True
                else:
                    n_bef = max(sum(class_dist_before.values()), 1)
                    n_aft = max(sum(class_dist.values()), 1)
                    max_delta = max(abs((class_dist.get(k, 0) / n_aft) - (v / n_bef)) for k, v in class_dist_before.items())
                    if max_delta > 0.15:
                        label_shift_detected = True
            if label_shift_detected:
                warnings.append(
                    "Deduplication substantially altered class prevalence (>15pp or dropped a class); "
                    "compare against dedup_mode='raw_preserve_repeats' before drawing prevalence conclusions."
                )
            if len(counts) > 1 and counts.min() > 0:
                imbalance_ratio = round(float(counts.max()) / float(counts.min()), 2)
                if imbalance_ratio >= 20.0:
                    warnings.append(
                        f"Severe class imbalance detected (max/min ratio={imbalance_ratio}); "
                        "do not rely on accuracy — use PR-AUC and Macro-F1."
                    )

        if inf_count > 0:
            warnings.append(f"Converted {inf_count} +/-Inf values to NaN for train-only imputation.")
        if dup_removed > 0:
            warnings.append(f"Removed {dup_removed} exact duplicate records prior to splitting (key={dedup_key_used}).")

        report = DataQualityReport(
            total_rows=total_before,
            total_columns=len(cleaned.columns),
            missing_values_before=missing_before,
            infinite_values_before=inf_count,
            duplicate_rows_removed=dup_removed,
            rows_after_cleaning=len(cleaned),
            class_distribution=class_dist,
            class_distribution_before=class_dist_before,
            dedup_mode=dedup_mode,
            dedup_key_columns=dedup_key_used,
            label_shift_detected=label_shift_detected,
            imbalance_ratio=imbalance_ratio,
            warnings=warnings,
        )
        return cleaned, report

    @staticmethod
    def audit_splits(
        *,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str | None = "timestamp",
        min_embargo_seconds: float = 0.0,
        require_temporal_order: bool = True,
    ) -> LeakageAuditReport:
        """Run mandatory pre-flight leakage checks across train, val, and test splits."""
        violations: list[str] = []

        # 1. Check forbidden identifier leakage columns
        forbidden_found = [col for col in feature_columns if col.strip().lower() in FORBIDDEN_LEAKAGE_COLUMNS]
        if forbidden_found:
            violations.append(f"Forbidden identifier/label columns present in feature matrix: {forbidden_found}")

        # 2. Check exact feature-row overlap across splits
        def _row_hashes(frame: pd.DataFrame) -> set[int]:
            if frame.empty:
                return set()
            cols = [c for c in feature_columns if c in frame.columns]
            if not cols:
                return set()
            hashed = pd.util.hash_pandas_object(frame[cols], index=False)
            return set(int(x) for x in hashed.tolist())

        train_h = _row_hashes(train_df)
        val_h = _row_hashes(val_df)
        test_h = _row_hashes(test_df)

        ov_tv = len(train_h & val_h)
        ov_tt = len(train_h & test_h)
        ov_vt = len(val_h & test_h)
        if ov_tv > 0 or ov_tt > 0 or ov_vt > 0:
            violations.append(
                f"Cross-split duplicate feature rows detected (train∩val={ov_tv}, train∩test={ov_tt}, val∩test={ov_vt})."
            )

        # 3. Check strict chronological monotonicity and embargo gap
        temporal_ok = True
        min_gap: float | None = None
        if (
            require_temporal_order
            and timestamp_column
            and timestamp_column in train_df.columns
            and timestamp_column in test_df.columns
            and not train_df.empty
            and not test_df.empty
        ):
            train_ts = pd.to_datetime(train_df[timestamp_column], utc=True)
            test_ts = pd.to_datetime(test_df[timestamp_column], utc=True)
            gaps: list[float] = []

            if not val_df.empty and timestamp_column in val_df.columns:
                val_ts = pd.to_datetime(val_df[timestamp_column], utc=True)
                gap_tv = (val_ts.min() - train_ts.max()).total_seconds()
                gap_vt = (test_ts.min() - val_ts.max()).total_seconds()
                gaps.extend([gap_tv, gap_vt])
                if gap_tv < min_embargo_seconds or gap_vt < min_embargo_seconds:
                    temporal_ok = False
                    violations.append(
                        f"Temporal ordering or embargo violated "
                        f"(train->val={gap_tv:.2f}s, val->test={gap_vt:.2f}s, "
                        f"required>={min_embargo_seconds:.2f}s)."
                    )
            else:
                gap_tt = (test_ts.min() - train_ts.max()).total_seconds()
                gaps.append(gap_tt)
                if gap_tt < min_embargo_seconds:
                    temporal_ok = False
                    violations.append(
                        f"Temporal ordering or embargo violated "
                        f"(train->test={gap_tt:.2f}s, required>={min_embargo_seconds:.2f}s)."
                    )

            min_gap = min(gaps) if gaps else None

        return LeakageAuditReport(
            passed=len(violations) == 0,
            exact_overlap_train_val=ov_tv,
            exact_overlap_train_test=ov_tt,
            exact_overlap_val_test=ov_vt,
            temporal_monotonicity_ok=temporal_ok,
            embargo_gap_seconds_observed=min_gap,
            forbidden_feature_columns_found=forbidden_found,
            violations=violations,
        )

    @staticmethod
    def quality_summary_dict(report: DataQualityReport) -> dict[str, Any]:
        """Serialize DataQualityReport into JSON-ready dict."""
        return {
            "total_rows": report.total_rows,
            "total_columns": report.total_columns,
            "missing_values_before": report.missing_values_before,
            "infinite_values_before": report.infinite_values_before,
            "duplicate_rows_removed": report.duplicate_rows_removed,
            "rows_after_cleaning": report.rows_after_cleaning,
            "class_distribution_before": report.class_distribution_before,
            "class_distribution": report.class_distribution,
            "dedup_mode": report.dedup_mode,
            "dedup_key_columns": report.dedup_key_columns,
            "label_shift_detected": report.label_shift_detected,
            "imbalance_ratio": report.imbalance_ratio,
            "warnings": report.warnings,
        }
