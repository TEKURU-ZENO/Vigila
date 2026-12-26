"""Phase 25: Unified Release Verification Gate (Manifest SHA-256 + Benchmark Schema + YAML + Provenance)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from research.validation.validate_benchmarks import validate_all_benchmarks
from research.validation.validate_manifest import validate_manifest


def verify_yaml_manifests() -> tuple[bool, list[str]]:
    errors: list[str] = []
    targets = [
        *sorted(Path(".github/workflows").glob("*.yml")),
        Path("docker-compose.yml"),
        Path("infrastructure/k8s/vigilia-api.yaml"),
    ]
    for p in targets:
        try:
            docs = list(yaml.safe_load_all(p.read_text(encoding="utf-8")))
            if not docs:
                errors.append(f"Empty YAML file: {p}")
        except Exception as exc:
            errors.append(f"Invalid YAML in {p}: {exc}")
    return len(errors) == 0, errors


def write_release_provenance(output_path: Path = Path("research/RELEASE_PROVENANCE.json")) -> dict[str, Any]:
    """Generate SLSA-style release provenance attestation linking git commit, manifest SHA-256, and lockfiles."""
    try:
        commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()  # noqa: S607
    except Exception:
        commit_sha = "unknown"

    manifest_path = Path("research/REPRODUCIBILITY_MANIFEST.json")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.exists() else ""
    lockfiles: dict[str, str] = {}
    for lf in ("uv.lock", "frontend/package-lock.json", "pyproject.toml"):
        p = Path(lf)
        if p.exists():
            lockfiles[lf] = hashlib.sha256(p.read_bytes()).hexdigest()

    prov = {
        "provenance_schema": "vigilia.release_provenance.v1",
        "release_version": "3.0.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit_sha": commit_sha,
        "reproducibility_manifest_path": str(manifest_path).replace("\\", "/"),
        "reproducibility_manifest_sha256": manifest_sha,
        "dependency_lockfile_sha256": lockfiles,
        "verification_gates": [
            "python -m research.validation.validate_manifest",
            "python -m research.validation.validate_benchmarks",
            "python -m ruff check backend tests scripts research",
            "python -m pytest -v",
            "npm --prefix frontend ci && npm --prefix frontend run typecheck && npm --prefix frontend run build",
        ],
    }
    output_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def main() -> None:
    all_ok = True
    for name, fn in (
        ("Manifest SHA-256", validate_manifest),
        ("Benchmark Provenance", validate_all_benchmarks),
        ("YAML Manifests", verify_yaml_manifests),
    ):
        ok, errs = fn()
        if not ok:
            all_ok = False
            for e in errs:
                print(f"[FAIL:{name}] {e}")
        else:
            print(f"[PASS] {name}")

    if not all_ok:
        sys.exit(1)
    prov = write_release_provenance()
    print(f"[OK] Release provenance written for commit {prov['git_commit_sha'][:12]}")


if __name__ == "__main__":
    main()
