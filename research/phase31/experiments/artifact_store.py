"""Stage 31.3 & 31.5: Compressed Prediction-Level Artifact Store (.npz + full 64-char SHA-256)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from research.phase31.data_audit.provenance import sha256_file


class PredictionArtifactStore:
    """Persists prediction-level arrays (.npz) so Stage 31.4 recomputes every metric strictly from disk."""

    def __init__(self, base_dir: Path = Path("research/phase31/outputs/predictions")) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_predictions(
        self,
        experiment_id: str,
        *,
        y_true: np.ndarray,
        scores: np.ndarray,
        session_block: np.ndarray,
        frozen_threshold: float,
        default_threshold: float = 0.5,
    ) -> dict[str, Any]:
        path = self.base_dir / f"{experiment_id}.npz"
        np.savez_compressed(
            path,
            y_true=np.asarray(y_true, dtype=np.uint8),
            scores=np.clip(np.asarray(scores, dtype=np.float32), 0.0, 1.0),
            session_block=np.asarray(session_block, dtype=np.int16),
            frozen_threshold=np.array([float(frozen_threshold)], dtype=np.float64),
            default_threshold=np.array([float(default_threshold)], dtype=np.float64),
        )
        return {
            "prediction_file": str(path).replace("\\", "/"),
            "prediction_sha256_64": sha256_file(path),
            "n_predictions": int(len(y_true)),
            "size_bytes": path.stat().st_size,
        }

    def load_predictions(self, experiment_id: str) -> dict[str, Any]:
        path = self.base_dir / f"{experiment_id}.npz"
        with np.load(path) as data:
            return {
                "y_true": data["y_true"].astype(np.uint8),
                "scores": data["scores"].astype(np.float32),
                "session_block": data["session_block"].astype(np.int16),
                "frozen_threshold": float(data["frozen_threshold"][0]),
                "default_threshold": float(data["default_threshold"][0]),
            }
