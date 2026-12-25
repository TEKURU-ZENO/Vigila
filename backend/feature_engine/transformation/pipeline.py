"""Reproducible PreprocessingPipeline fit strictly on training splits (no test leakage)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.feature_engine.extraction.extractor import (
    CANONICAL_CATEGORICAL_FEATURES,
    CANONICAL_NUMERIC_FEATURES,
)

# Skewed non-negative traffic rate/volume columns that benefit from log1p compression
_LOG1P_COLUMNS: frozenset[str] = frozenset(
    {
        "duration_sec",
        "bytes_sent",
        "bytes_received",
        "packets_sent",
        "packets_received",
        "total_bytes",
        "total_packets",
        "bytes_per_sec",
        "packets_per_sec",
        "bytes_per_packet_sent",
        "bytes_per_packet_received",
    }
)


@dataclass
class PreprocessingState:
    """Serializable parameters learned strictly on the training split."""

    numeric_columns: list[str]
    categorical_columns: list[str]
    medians: dict[str, float] = field(default_factory=dict)
    iqr_scales: dict[str, float] = field(default_factory=dict)
    clip_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    categories: dict[str, list[str]] = field(default_factory=dict)
    output_feature_names: list[str] = field(default_factory=list)
    fingerprint_sha256: str = ""


class PreprocessingPipeline:
    """Deterministic, serializable train-only feature transformer."""

    def __init__(
        self,
        *,
        numeric_columns: list[str] | None = None,
        categorical_columns: list[str] | None = None,
        clip_quantiles: tuple[float, float] = (0.001, 0.999),
    ) -> None:
        self.numeric_columns = list(numeric_columns or CANONICAL_NUMERIC_FEATURES)
        self.categorical_columns = list(categorical_columns or CANONICAL_CATEGORICAL_FEATURES)
        self.clip_quantiles = clip_quantiles
        self.state: PreprocessingState | None = None

    @property
    def is_fitted(self) -> bool:
        return self.state is not None

    def fit(self, train_df: pd.DataFrame) -> PreprocessingPipeline:
        """Fit imputation medians, quantile clip bounds, robust scales, and categories on train_df ONLY."""
        if train_df.empty:
            raise ValueError("Cannot fit PreprocessingPipeline on an empty training DataFrame.")

        medians: dict[str, float] = {}
        iqr_scales: dict[str, float] = {}
        clip_bounds: dict[str, tuple[float, float]] = {}
        categories: dict[str, list[str]] = {}
        output_names: list[str] = []

        for col in self.numeric_columns:
            raw = (
                pd.to_numeric(train_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                if col in train_df.columns
                else pd.Series(np.zeros(len(train_df), dtype=float))
            )
            valid = raw.dropna()
            median_val = float(valid.median()) if len(valid) > 0 else 0.0
            filled = raw.fillna(median_val).to_numpy(dtype=float)

            lo = float(np.quantile(filled, self.clip_quantiles[0]))
            hi = float(np.quantile(filled, self.clip_quantiles[1]))
            clipped = np.clip(filled, lo, hi)
            if col in _LOG1P_COLUMNS:
                clipped = np.log1p(np.maximum(clipped, 0.0))

            med_post = float(np.median(clipped))
            q25, q75 = np.percentile(clipped, [25, 75])
            iqr = float(q75 - q25)
            scale = iqr if iqr > 1e-6 else float(np.std(clipped)) or 1.0

            medians[col] = med_post
            iqr_scales[col] = scale
            clip_bounds[col] = (lo, hi)
            output_names.append(col)

        for col in self.categorical_columns:
            cats = (
                sorted({str(v) for v in train_df[col].fillna("OTHER").tolist()})
                if col in train_df.columns
                else ["OTHER"]
            )
            if "OTHER" not in cats:
                cats.append("OTHER")
            categories[col] = cats
            output_names.extend(f"{col}__{cat}" for cat in cats)

        state = PreprocessingState(
            numeric_columns=self.numeric_columns,
            categorical_columns=self.categorical_columns,
            medians=medians,
            iqr_scales=iqr_scales,
            clip_bounds=clip_bounds,
            categories=categories,
            output_feature_names=output_names,
        )
        canonical_json = json.dumps(
            self._state_to_dict(state), sort_keys=True, separators=(",", ":")
        )
        state.fingerprint_sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        self.state = state
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform a DataFrame using strictly frozen training statistics."""
        if self.state is None:
            raise RuntimeError("PreprocessingPipeline must be fitted before calling transform().")

        cols_out: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {}
        n = len(df)

        for col in self.state.numeric_columns:
            if col in df.columns:
                raw = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            else:
                raw = pd.Series(np.zeros(n, dtype=float))
            lo, hi = self.state.clip_bounds[col]
            # Fill NaN using pre-log neutral midpoint or 0.0 before clipping
            pre_fill = 0.0 if col in _LOG1P_COLUMNS else self.state.medians[col]
            arr = raw.fillna(pre_fill).to_numpy(dtype=float)
            clipped = np.clip(arr, lo, hi)
            if col in _LOG1P_COLUMNS:
                clipped = np.log1p(np.maximum(clipped, 0.0))
            scaled = (clipped - self.state.medians[col]) / self.state.iqr_scales[col]
            cols_out[col] = scaled.astype(np.float64)

        for col in self.state.categorical_columns:
            series = (
                df[col].fillna("OTHER").astype(str)
                if col in df.columns
                else pd.Series(["OTHER"] * n)
            )
            known = set(self.state.categories[col])
            normalized = series.where(series.isin(known), "OTHER")
            for cat in self.state.categories[col]:
                cols_out[f"{col}__{cat}"] = (normalized == cat).to_numpy(dtype=np.float64)

        return pd.DataFrame(cols_out, index=df.index)[self.state.output_feature_names]

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)

    @staticmethod
    def _state_to_dict(state: PreprocessingState) -> dict[str, Any]:
        return {
            "numeric_columns": state.numeric_columns,
            "categorical_columns": state.categorical_columns,
            "medians": state.medians,
            "iqr_scales": state.iqr_scales,
            "clip_bounds": {k: list(v) for k, v in state.clip_bounds.items()},
            "categories": state.categories,
            "output_feature_names": state.output_feature_names,
        }

    def save(self, path: Path) -> None:
        """Persist fitted preprocessing parameters to deterministic JSON."""
        if self.state is None:
            raise RuntimeError("Cannot save an unfitted PreprocessingPipeline.")
        payload = self._state_to_dict(self.state)
        payload["fingerprint_sha256"] = self.state.fingerprint_sha256
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> PreprocessingPipeline:
        """Restore a fitted PreprocessingPipeline from JSON."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        pipeline = cls(
            numeric_columns=payload["numeric_columns"],
            categorical_columns=payload["categorical_columns"],
        )
        pipeline.state = PreprocessingState(
            numeric_columns=payload["numeric_columns"],
            categorical_columns=payload["categorical_columns"],
            medians={k: float(v) for k, v in payload["medians"].items()},
            iqr_scales={k: float(v) for k, v in payload["iqr_scales"].items()},
            clip_bounds={k: (float(v[0]), float(v[1])) for k, v in payload["clip_bounds"].items()},
            categories=payload["categories"],
            output_feature_names=payload["output_feature_names"],
            fingerprint_sha256=str(payload["fingerprint_sha256"]),
        )
        return pipeline
