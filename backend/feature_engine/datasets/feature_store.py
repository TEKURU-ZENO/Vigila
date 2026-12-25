"""Versioned Parquet FeatureStore & DatasetVersionManager with DVC provenance manifests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from backend.feature_engine.datasets.loaders import LoadedDataset
from backend.feature_engine.datasets.splitter import DatasetSplit
from backend.feature_engine.transformation.pipeline import PreprocessingPipeline
from backend.feature_engine.validation.validator import DataValidator


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class StoredDatasetVersion:
    """Immutable reference to a versioned, leak-audited Parquet feature bundle."""

    dataset_version_id: str
    bundle_dir: Path
    manifest_path: Path
    train_path: Path
    val_path: Path
    test_path: Path
    pipeline_path: Path
    manifest: dict[str, Any]


class FeatureStore:
    """Persists and retrieves reproducible, provenance-tracked Parquet feature splits."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def materialize_split(
        self,
        *,
        version_id: str,
        loaded_dataset: LoadedDataset,
        split: DatasetSplit,
        pipeline: PreprocessingPipeline | None = None,
        require_leakage_pass: bool = True,
    ) -> StoredDatasetVersion:
        """Fit train-only preprocessing, write Parquet splits, and save provenance manifest."""
        if require_leakage_pass and not split.leakage_audit.passed:
            raise ValueError(
                f"Refusing to materialize split '{version_id}' due to leakage violations: "
                f"{split.leakage_audit.violations}"
            )

        bundle_dir = self.root_dir / version_id
        bundle_dir.mkdir(parents=True, exist_ok=True)

        pipe = pipeline or PreprocessingPipeline()
        x_train = pipe.fit_transform(split.train)
        x_val = pipe.transform(split.val)
        x_test = pipe.transform(split.test)

        def _attach_targets(features_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
            out = features_df.copy()
            for meta_col in ("timestamp", "label", "is_malicious", "scenario", "dataset_source"):
                if meta_col in meta_df.columns:
                    out[meta_col] = meta_df[meta_col].to_numpy()
            return out

        train_path = bundle_dir / "train.parquet"
        val_path = bundle_dir / "val.parquet"
        test_path = bundle_dir / "test.parquet"
        pipeline_path = bundle_dir / "preprocessing_pipeline.json"
        manifest_path = bundle_dir / "manifest.json"

        _attach_targets(x_train, split.train).to_parquet(train_path, index=False)
        _attach_targets(x_val, split.val).to_parquet(val_path, index=False)
        _attach_targets(x_test, split.test).to_parquet(test_path, index=False)
        pipe.save(pipeline_path)

        manifest: dict[str, Any] = {
            "dataset_version_id": version_id,
            "created_at": datetime.now(UTC).isoformat(),
            "dataset_name": loaded_dataset.dataset_name,
            "source_sha256": loaded_dataset.source_sha256,
            "regime": split.regime,
            "description": split.description,
            "limitations": list(loaded_dataset.limitations),
            "quality_report": DataValidator.quality_summary_dict(loaded_dataset.quality_report),
            "leakage_audit": {
                "passed": split.leakage_audit.passed,
                "exact_overlap_train_val": split.leakage_audit.exact_overlap_train_val,
                "exact_overlap_train_test": split.leakage_audit.exact_overlap_train_test,
                "exact_overlap_val_test": split.leakage_audit.exact_overlap_val_test,
                "temporal_monotonicity_ok": split.leakage_audit.temporal_monotonicity_ok,
                "embargo_gap_seconds_observed": split.leakage_audit.embargo_gap_seconds_observed,
                "violations": split.leakage_audit.violations,
            },
            "preprocessing_fingerprint": pipe.state.fingerprint_sha256 if pipe.state else "",
            "feature_columns": pipe.state.output_feature_names if pipe.state else [],
            "row_counts": {
                "train": len(split.train),
                "val": len(split.val),
                "test": len(split.test),
            },
            "artifacts": {
                "train.parquet": _sha256_file(train_path),
                "val.parquet": _sha256_file(val_path),
                "test.parquet": _sha256_file(test_path),
                "preprocessing_pipeline.json": _sha256_file(pipeline_path),
            },
            "dvc_tracking": {
                "recommended_command": f"dvc add {bundle_dir.as_posix()}",
                "tracked_files": ["train.parquet", "val.parquet", "test.parquet"],
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        return StoredDatasetVersion(
            dataset_version_id=version_id,
            bundle_dir=bundle_dir,
            manifest_path=manifest_path,
            train_path=train_path,
            val_path=val_path,
            test_path=test_path,
            pipeline_path=pipeline_path,
            manifest=manifest,
        )

    def load_version(
        self, version_id: str
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        """Load materialized splits and verify artifact SHA-256 integrity against manifest."""
        bundle_dir = self.root_dir / version_id
        manifest_path = bundle_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Dataset version '{version_id}' not found in {self.root_dir}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for fname, expected_hash in manifest["artifacts"].items():
            fpath = bundle_dir / fname
            actual_hash = _sha256_file(fpath)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Integrity check failed for {fpath}: expected {expected_hash}, got {actual_hash}"
                )

        return (
            pd.read_parquet(bundle_dir / "train.parquet"),
            pd.read_parquet(bundle_dir / "val.parquet"),
            pd.read_parquet(bundle_dir / "test.parquet"),
            manifest,
        )
