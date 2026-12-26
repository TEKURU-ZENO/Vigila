"""Phase 25: Generate CycloneDX 1.5 SBOMs for Python and Frontend dependencies."""

from __future__ import annotations

import importlib.metadata
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def generate_python_sbom(output_path: Path = Path("sbom-python.cdx.json")) -> dict[str, Any]:
    """Generate a CycloneDX 1.5 JSON SBOM from installed Python distributions."""
    components = []
    for dist in sorted(importlib.metadata.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
        name = dist.metadata["Name"]
        version = dist.version
        if not name:
            continue
        components.append(
            {
                "type": "library",
                "name": name,
                "version": version,
                "purl": f"pkg:pypi/{name.lower()}@{version}",
            }
        )
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(UTC).isoformat(),
            "component": {"type": "application", "name": "vigilia-backend", "version": "3.0.0"},
        },
        "components": components,
    }
    output_path.write_text(json.dumps(sbom, indent=2), encoding="utf-8")
    return sbom


def generate_frontend_sbom(
    lockfile_path: Path = Path("frontend/package-lock.json"),
    output_path: Path = Path("sbom-frontend.cdx.json"),
) -> dict[str, Any]:
    """Generate a CycloneDX 1.5 JSON SBOM including transitive dependencies from package-lock.json."""
    lock = json.loads(lockfile_path.read_text(encoding="utf-8"))
    components = []
    for pkg_key, info in sorted(lock.get("packages", {}).items()):
        if not pkg_key.startswith("node_modules/"):
            continue
        name = pkg_key.split("node_modules/")[-1]
        version = str(info.get("version", "unknown"))
        components.append(
            {
                "type": "library",
                "name": name,
                "version": version,
                "purl": f"pkg:npm/{name}@{version}",
                "hashes": [{"alg": "SHA-512", "content": str(info["integrity"])}] if "integrity" in info else [],
            }
        )
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(UTC).isoformat(),
            "component": {"type": "application", "name": "vigilia-command-center", "version": "3.0.0"},
        },
        "components": components,
    }
    output_path.write_text(json.dumps(sbom, indent=2), encoding="utf-8")
    return sbom


if __name__ == "__main__":
    py_bom = generate_python_sbom()
    js_bom = generate_frontend_sbom()
    print(f"Generated CycloneDX 1.5 SBOMs: Python={len(py_bom['components'])}, Node={len(js_bom['components'])}")
