"""Stage 31.5: Unified Phase 31 Reproducibility Validator & SHA-256 Artifact Freeze."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from research.phase31.data_audit.provenance import sha256_file
from research.phase31.literature_registry.doi_verifier import verify_literature_registry
from research.phase31.validation.validate_data import validate_phase31_data
from research.phase31.validation.validate_metrics import validate_phase31_metrics
from research.phase31.validation.validate_protocol import validate_phase31_protocol


def build_phase31_artifact_manifest(
    output_path: Path = Path("research/phase31/outputs/manifests/phase31_sha256_manifest.json"),
) -> dict[str, Any]:
    """Generate canonical full 64-character SHA-256 manifest for all Phase 31 artifacts."""
    artifact_paths = [
        "research/phase31/literature_registry/references.json",
        "research/phase31/literature_registry/dataset_registry.json",
        "research/literature/ids_generalization_matrix.csv",
        "research/literature/RELATED_WORK.md",
        "research/phase31/outputs/manifests/v3_0_0_baseline_freeze.json",
        "research/phase31/outputs/data_accounting/canonical_data_inventory.json",
        "research/phase31/outputs/data_accounting/dataset_provenance_manifest.json",
        "research/phase31/outputs/replication/xenids_replication_manifest.json",
        "research/phase31/outputs/replication/five_uda_canonical_manifest.json",
        "research/phase31/outputs/extension/unified_experiments_index.json",
        "research/phase31/outputs/statistics/phase31_validated_statistics.json",
        "research/phase31/outputs/statistics/phase31_operational_benchmark.json",
        "research/phase31/outputs/manifests/prediction_archive_manifest.json",
    ]
    for opt in (
        "research/phase31/outputs/extension/phase31_closure_extensions.json",
        "research/phase31/outputs/statistics/phase31_conformal_evaluation.json",
    ):
        if Path(opt).exists():
            artifact_paths.append(opt)
    hashes: dict[str, dict[str, Any]] = {}
    for rel in artifact_paths:
        p = Path(rel)
        if not p.exists():
            raise FileNotFoundError(f"Cannot freeze Phase 31 manifest; missing {rel}")
        hashes[rel] = {
            "sha256_full_64": sha256_file(p),
            "size_bytes": p.stat().st_size,
        }

    manifest = {
        "schema": "vigilia.phase31.sha256_manifest.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "total_artifacts": len(hashes),
        "artifacts": hashes,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def validate_all_phase31() -> tuple[bool, list[str]]:
    errors: list[str] = []
    ok_lit, e_lit, _ = verify_literature_registry()
    if not ok_lit:
        errors.extend([f"[literature] {e}" for e in e_lit])
    for name, fn in (
        ("data", validate_phase31_data),
        ("protocol", validate_phase31_protocol),
        ("metrics", validate_phase31_metrics),
    ):
        ok, errs = fn()
        if not ok:
            errors.extend([f"[{name}] {e}" for e in errs])
    return len(errors) == 0, errors


if __name__ == "__main__":
    ok, errs = validate_all_phase31()
    if not ok:
        for e in errs:
            print(f"[FAIL] {e}")
        sys.exit(1)
    man = build_phase31_artifact_manifest()
    print(
        f"[PASS] All Phase 31 validators passed; froze {man['total_artifacts']} artifacts in phase31_sha256_manifest.json."
    )
