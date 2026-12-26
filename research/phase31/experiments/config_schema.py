"""Stage 31.3: Canonical Experiment Configuration Schema (every required field explicitly declared)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from research.phase31.data_audit.provenance import sha256_json


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Immutable Stage 31.3 experiment configuration declaring full split, schema & protocol provenance."""

    experiment_id: str
    track: str  # "unified_extension" | "xenids_replication" | "five_uda_canonical_replication"
    source_dataset: str
    target_dataset: str
    feature_schema: dict[str, Any]
    label_mapping: str
    preprocessing_config: dict[str, Any]
    adaptation_method: str
    model_config: dict[str, Any]
    random_seed: int
    threshold_selection_method: str
    calibration_method: str
    train_split: dict[str, Any]
    validation_split: dict[str, Any]
    test_split: dict[str, Any]
    regime: str
    reproduction_fidelity: str
    target_labels_used_in_adaptation: bool

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["config_sha256_64"] = sha256_json(d)
        return d
