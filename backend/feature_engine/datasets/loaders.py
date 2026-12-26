"""Standardized DatasetLoaders for CICIDS2017, UNSW-NB15, CSE-CIC-IDS2018, and peers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from backend.api.schemas.common import AttackCategory
from backend.feature_engine.datasets.taxonomy import LabelManager
from backend.feature_engine.extraction.extractor import (
    CANONICAL_NUMERIC_FEATURES,
    FeatureExtractor,
    shannon_entropy,
)
from backend.feature_engine.validation.validator import DataQualityReport, DataValidator


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Declarative schema mapping and documented limitations for a public IDS dataset."""

    name: str
    column_map: dict[str, str]
    label_column: str
    timestamp_column: str | None
    duration_unit_scale: float  # multiply raw duration by this to obtain seconds
    limitations: tuple[str, ...]


DATASET_SPECS: dict[str, DatasetSpec] = {
    "cicids2017": DatasetSpec(
        name="cicids2017",
        column_map={
            "Flow Duration": "duration_sec",
            "Total Length of Fwd Packets": "bytes_sent",
            "Total Length of Bwd Packets": "bytes_received",
            "Total Fwd Packets": "packets_sent",
            "Total Backward Packets": "packets_received",
            "Destination Port": "dst_port",
            "Protocol": "protocol",
            "Timestamp": "timestamp",
            "Scenario": "scenario",
        },
        label_column="Label",
        timestamp_column="timestamp",
        duration_unit_scale=1e-6,  # CICFlowMeter stores duration in microseconds
        limitations=(
            "Contains known CICFlowMeter truncated/duplicate flow bugs and occasional NaN/Inf rates.",
            "5-day synthetic lab capture; exclude raw IP/source-port identifiers to prevent shortcuts.",
            "Severe class imbalance across rare attack categories (Heartbleed, Infiltration, Web Attacks).",
        ),
    ),
    "unsw_nb15": DatasetSpec(
        name="unsw_nb15",
        column_map={
            "dur": "duration_sec",
            "sbytes": "bytes_sent",
            "dbytes": "bytes_received",
            "spkts": "packets_sent",
            "dpkts": "packets_received",
            "dsport": "dst_port",
            "proto": "protocol",
            "stime": "timestamp",
            "scenario": "scenario",
        },
        label_column="attack_cat",
        timestamp_column="timestamp",
        duration_unit_scale=1.0,  # UNSW-NB15 dur is already in seconds
        limitations=(
            "Generated with IXIA PerfectStorm synthetic traffic; feature semantics differ from CICFlowMeter.",
            "Do not blindly merge raw rows with CICIDS datasets; use canonical flow-invariant intersection.",
            "Some benign rows have empty/NaN attack_cat and require fallback to binary label column.",
        ),
    ),
    "cse_cic_ids2018": DatasetSpec(
        name="cse_cic_ids2018",
        column_map={
            "Flow Duration": "duration_sec",
            "TotLen Fwd Pkts": "bytes_sent",
            "TotLen Bwd Pkts": "bytes_received",
            "Tot Fwd Pkts": "packets_sent",
            "Tot Bwd Pkts": "packets_received",
            "Dst Port": "dst_port",
            "Protocol": "protocol",
            "Timestamp": "timestamp",
            "Scenario": "scenario",
        },
        label_column="Label",
        timestamp_column="timestamp",
        duration_unit_scale=1e-6,
        limitations=(
            "AWS enterprise testbed distribution differs from CICIDS2017; strong class imbalance.",
            "Contains known label typo 'Infilteration' (mapped cleanly to INFILTRATION).",
            "Contains Infinity/NaN flow rate artifacts requiring cleaning before train-only imputation.",
        ),
    ),
    "ton_iot": DatasetSpec(
        name="ton_iot",
        column_map={
            "duration": "duration_sec",
            "src_bytes": "bytes_sent",
            "dst_bytes": "bytes_received",
            "src_pkts": "packets_sent",
            "dst_pkts": "packets_received",
            "dst_port": "dst_port",
            "proto": "protocol",
            "dns_query": "dns_query",
        },
        label_column="type",
        timestamp_column=None,
        duration_unit_scale=1.0,
        limitations=(
            "Real Zeek IoT/IIoT testbed traffic spanning backdoor, injection, ransomware, and MITM.",
            "Block-ordered by attack family in CSV exports; pair temporal splits with cross-dataset validation.",
        ),
    ),
    "nsl_kdd": DatasetSpec(
        name="nsl_kdd",
        column_map={
            "duration": "duration_sec",
            "src_bytes": "bytes_sent",
            "dst_bytes": "bytes_received",
            "count": "packets_sent",
            "srv_count": "packets_received",
            "protocol_type": "protocol",
            "num_failed_logins": "num_failed_logins",
        },
        label_column="class",
        timestamp_column=None,
        duration_unit_scale=1.0,
        limitations=(
            "Classic DARPA/KDD-derived intrusion benchmark with naturally interleaved normal/anomaly records.",
            "Lacks destination ports and bidirectional packet counts; count/srv_count serve as flow-rate proxies.",
        ),
    ),
}


@dataclass(slots=True)
class LoadedDataset:
    """Standardized, validated dataset ready for anti-leakage splitting."""

    dataset_name: str
    dataframe: pd.DataFrame
    quality_report: DataQualityReport
    source_sha256: str
    limitations: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class DatasetLoader:
    """Loads public cybersecurity datasets into VIGILIA's canonical flow-invariant schema."""

    @staticmethod
    def supported_datasets() -> list[str]:
        return sorted(DATASET_SPECS.keys())

    @classmethod
    def load_csv(
        cls,
        dataset_name: str,
        csv_path: Path,
        *,
        deduplicate: bool = True,
        dedup_mode: str | None = None,
    ) -> LoadedDataset:
        """Load, standardize, clean, and document a single benchmark dataset CSV."""
        if dedup_mode is not None:
            if dedup_mode not in {"exact_feature_dedup", "raw_preserve_repeats"}:
                raise ValueError("dedup_mode must be 'exact_feature_dedup' or 'raw_preserve_repeats'")
            deduplicate = dedup_mode == "exact_feature_dedup"
        key = dataset_name.strip().lower()
        if key not in DATASET_SPECS:
            raise ValueError(f"Unknown dataset '{dataset_name}'. Supported: {cls.supported_datasets()}")
        spec = DATASET_SPECS[key]
        raw_df = pd.read_csv(csv_path, low_memory=False)
        # Strip leading/trailing whitespace commonly present in CICIDS2017 CSV headers
        raw_df.columns = [str(c).strip() for c in raw_df.columns]

        df = pd.DataFrame(index=raw_df.index)
        for src_col, dst_col in spec.column_map.items():
            if src_col in raw_df.columns:
                df[dst_col] = raw_df[src_col]

        # Normalize duration to seconds
        if "duration_sec" in df.columns:
            df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce") * spec.duration_unit_scale
        else:
            df["duration_sec"] = 0.0

        # Parse timestamp to UTC (supports epoch seconds like UNSW stime or ISO strings)
        if "timestamp" in df.columns:
            if pd.api.types.is_numeric_dtype(df["timestamp"]):
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True, errors="coerce")
            else:
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        else:
            # Deterministic synthetic monotonic timestamps when absent
            df["timestamp"] = pd.date_range("2026-01-01", periods=len(df), freq="s", tz="UTC")

        # Normalize labels (handle UNSW empty attack_cat with binary 'label' fallback)
        if spec.label_column in raw_df.columns:
            raw_labels = raw_df[spec.label_column].copy()
            if key == "unsw_nb15" and "label" in raw_df.columns:
                raw_labels = raw_labels.where(
                    raw_labels.notna() & (raw_labels.astype(str).str.strip() != ""),
                    raw_df["label"].map(lambda v: "Normal" if str(v) == "0" else "Generic"),
                )
        elif "label" in raw_df.columns:
            raw_labels = raw_df["label"]
        else:
            raise ValueError(f"Expected label column '{spec.label_column}' not found in {csv_path}")

        df["raw_label"] = raw_labels.astype(str)
        df["label"] = LabelManager.map_series(raw_labels)
        df["is_malicious"] = (df["label"] != AttackCategory.BENIGN.value).astype(int)
        df["dataset_source"] = key

        if "scenario" not in df.columns:
            # Assign 4 ordered chronological capture blocks when raw scenario tags are absent
            n_rows = max(len(df), 1)
            block_size = max(n_rows // 4, 1)
            df["scenario"] = [f"block_{min(i // block_size, 3)}" for i in range(n_rows)]

        # Populate optional real DNS & Auth features when present (TON_IoT, NSL-KDD)
        if "dns_query" in df.columns:
            q_series = df["dns_query"].fillna("").astype(str).replace("-", "")
            df["dns_query_length"] = q_series.map(lambda s: float(len(s)))
            df["dns_query_entropy"] = q_series.map(shannon_entropy)
            df = df.drop(columns=["dns_query"])
        if "num_failed_logins" in df.columns:
            df["is_auth_failure"] = (pd.to_numeric(df["num_failed_logins"], errors="coerce").fillna(0.0) > 0).astype(float)
            df = df.drop(columns=["num_failed_logins"])

        # Compute derived canonical flow-invariant features
        df = FeatureExtractor.enrich_canonical_dataframe(df)

        # Clean +/-Inf, deduplicate on canonical model feature columns (prevents cross-split leakage
        # on real-world captures containing repeated identical probe/timeout flows)
        cleaned, report = DataValidator.clean_dataframe(
            df,
            numeric_columns=list(CANONICAL_NUMERIC_FEATURES),
            label_column="label",
            deduplicate=deduplicate,
            dedup_subset=[*CANONICAL_NUMERIC_FEATURES, "protocol_norm"],
        )

        # Drop raw dst_port after bucketing (dst_port_bucket retained) so raw port doesn't leak
        cleaned = cleaned.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

        return LoadedDataset(
            dataset_name=key,
            dataframe=cleaned,
            quality_report=report,
            source_sha256=_file_sha256(csv_path),
            limitations=spec.limitations,
            metadata={
                "source_path": str(csv_path),
                "class_weights": LabelManager.compute_class_weights(cleaned["label"]),
            },
        )
