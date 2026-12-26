"""Phase 25: Automated Reproducibility Manifest & Full 64-char SHA-256 Checksum Validator."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_manifest(manifest_path: Path = Path("research/REPRODUCIBILITY_MANIFEST.json")) -> tuple[bool, list[str]]:
    """Verify every artifact in REPRODUCIBILITY_MANIFEST.json exists and matches its full 64-char SHA-256."""
    errors: list[str] = []
    if not manifest_path.exists():
        return False, [f"Manifest not found: {manifest_path}"]

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = data.get("artifact_sha256", {})
    if not artifacts:
        errors.append("Manifest contains empty artifact_sha256 mapping.")
        return False, errors

    for rel_path, expected_sha in artifacts.items():
        if not isinstance(expected_sha, str) or not SHA256_RE.match(expected_sha):
            errors.append(f"Non-64-char or malformed SHA-256 for {rel_path}: {expected_sha!r}")
            continue
        p = Path(rel_path)
        if not p.exists():
            errors.append(f"Missing manifest artifact: {rel_path}")
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected_sha:
            errors.append(f"SHA-256 mismatch for {rel_path}: expected {expected_sha}, got {actual}")

    return len(errors) == 0, errors


def main() -> None:
    ok, errors = validate_manifest()
    if not ok:
        for err in errors:
            print(f"[FAIL] {err}")
        sys.exit(1)
    manifest = json.loads(Path("research/REPRODUCIBILITY_MANIFEST.json").read_text(encoding="utf-8"))
    print(f"[OK] Verified {len(manifest['artifact_sha256'])} full 64-char SHA-256 release artifacts.")


if __name__ == "__main__":
    main()
