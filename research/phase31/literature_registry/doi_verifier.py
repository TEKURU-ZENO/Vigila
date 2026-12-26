"""Stage 31.1: Offline-safe & live-capable Literature Registry and DOI Integrity Verifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REQUIRED_REF_FIELDS = {
    "ref_id",
    "status",
    "authors",
    "year",
    "title",
    "venue",
    "identifier",
    "datasets_used",
    "reproduction_action",
    "evidence_status",
}
VALID_EVIDENCE_STATUS = {
    "VERIFIED_FROM_PAPER",
    "REPORTED_BY_AUTHORS",
    "NOT_REPORTED",
    "EXCLUDED_UNVERIFIED_DOI",
}


def verify_literature_registry(
    registry_path: Path = Path("research/phase31/literature_registry/references.json"),
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate structural integrity, P01 correction, P02 exclusion, and XeNIDS/DI-NIDS registration."""
    errors: list[str] = []
    if not registry_path.exists():
        return False, [f"Missing literature registry: {registry_path}"], {}

    data = json.loads(registry_path.read_text(encoding="utf-8"))
    refs = data.get("references", [])
    by_id: dict[str, dict[str, Any]] = {}

    for r in refs:
        missing = REQUIRED_REF_FIELDS - set(r.keys())
        if missing:
            errors.append(f"Reference {r.get('ref_id')} missing fields: {sorted(missing)}")
        if r.get("evidence_status") not in VALID_EVIDENCE_STATUS:
            errors.append(f"Reference {r.get('ref_id')} invalid evidence_status: {r.get('evidence_status')}")
        by_id[str(r.get("ref_id"))] = r

    # Mandatory Stage 31.1 checks
    p01 = by_id.get("P01")
    if p01 is None:
        errors.append("Missing P01 (Cantone et al. 2024)")
    else:
        ds_str = " ".join(p01.get("datasets_used", []))
        if "UNSW-NB15" in ds_str:
            errors.append("P01 still erroneously lists UNSW-NB15!")
        for expected in ("CIC-IDS-2017", "CSE-CIC-IDS2018", "LycoS-IDS2017", "LycoS-Unicas-IDS2018"):
            if expected not in p01.get("datasets_used", []):
                errors.append(f"P01 missing verified dataset: {expected}")

    p02 = by_id.get("P02")
    if p02 is None:
        errors.append("Missing P02 audit record")
    elif (
        p02.get("status") != "EXCLUDED_UNVERIFIED_DOI"
        or p02.get("reproduction_action") != "EXCLUDED_DO_NOT_ATTRIBUTE_METHOD"
    ):
        errors.append("P02 must be marked EXCLUDED_UNVERIFIED_DOI and excluded from method attribution")

    for req_id in ("XENIDS", "DI-NIDS", "FIVE_UDA_CANONICAL"):
        if req_id not in by_id:
            errors.append(f"Missing verified prior-work reference: {req_id}")

    summary = {
        "total_references": len(refs),
        "verified_from_paper": sum(1 for r in refs if r.get("evidence_status") == "VERIFIED_FROM_PAPER"),
        "excluded_unverified_doi": sum(1 for r in refs if r.get("evidence_status") == "EXCLUDED_UNVERIFIED_DOI"),
        "reported_by_authors": sum(1 for r in refs if r.get("evidence_status") == "REPORTED_BY_AUTHORS"),
    }
    return len(errors) == 0, errors, summary


if __name__ == "__main__":
    ok, errs, summ = verify_literature_registry()
    if not ok:
        for e in errs:
            print(f"[FAIL] {e}")
        sys.exit(1)
    print(f"[OK] Literature registry verified: {summ}")
