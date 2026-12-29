"""Package Phase 31 prediction-level .npz artifacts with a SHA-256 archival manifest.

Allows publishing the gitignored prediction arrays (`research/phase31/outputs/predictions/*.npz`)
as a versioned GitHub Release asset or Zenodo deposit so independent reviewers can re-run
`research.phase31.evaluation.statistical_tests.recompute` without retraining all 100 models.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def package_phase31_predictions(
    pred_dir: Path = Path("research/phase31/outputs/predictions"),
    archive_path: Path = Path("phase31_predictions_bundle.tar.gz"),
    manifest_path: Path = Path("research/phase31/outputs/manifests/prediction_archive_manifest.json"),
    *,
    write_tarball: bool = True,
) -> dict[str, Any]:
    files = sorted(pred_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz prediction files found in {pred_dir}")

    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for f in files:
        sz = f.stat().st_size
        total_bytes += sz
        entries.append(
            {
                "file": f.name,
                "size_bytes": sz,
                "sha256_full_64": _sha256(f),
            }
        )

    tar_sha: str | None = None
    tar_bytes: int | None = None
    if write_tarball:
        with tarfile.open(archive_path, "w:gz") as tf:
            for f in files:
                tf.add(f, arcname=f.name)
        tar_sha = _sha256(archive_path)
        tar_bytes = archive_path.stat().st_size

    manifest = {
        "schema": "vigilia.phase31.prediction_archive_manifest.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "prediction_file_count": len(entries),
        "total_uncompressed_npz_bytes": total_bytes,
        "archive_filename": archive_path.name,
        "archive_size_bytes": tar_bytes,
        "archive_sha256_full_64": tar_sha,
        "archival_note": (
            "Individual .npz files and the .tar.gz bundle are excluded from Git history (.gitignore) "
            "to keep clone size small; upload the bundle to GitHub Releases or Zenodo and verify via SHA-256."
        ),
        "files": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    man = package_phase31_predictions(write_tarball=False)
    print(
        f"Indexed {man['prediction_file_count']} Phase 31 prediction .npz files "
        f"({man['total_uncompressed_npz_bytes'] / (1024 * 1024):.2f} MiB) -> prediction_archive_manifest.json"
    )
