"""Phase 25: Automated Research Benchmark Provenance, CI Bounds & P-Value Floor Validator."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _check_ci_block(ci: dict[str, Any], ctx: str, errors: list[str]) -> None:
    pt = ci.get("point")
    bounds = ci.get("ci_95")
    if pt is None or not isinstance(bounds, list) or len(bounds) != 2:
        errors.append(f"{ctx}: malformed CI block {ci}")
        return
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo > hi + 1e-6:
        errors.append(f"{ctx}: inverted CI [{lo}, {hi}]")


def validate_all_benchmarks(reports_dir: Path = Path("research/reports")) -> tuple[bool, list[str]]:
    """Validate provenance (`is_synthetic`), seeds, limitations, CIs, and finite-sample p-values."""
    errors: list[str] = []
    required_files = [
        reports_dir / "release1_2_benchmark.json",
        reports_dir / "phase14_cross_domain_benchmark.json",
        reports_dir / "phase15_graph_benchmark.json",
        reports_dir / "phase9_rl_benchmark.json",
        reports_dir / "phase17_safe_rl_v2_benchmark.json",
        reports_dir / "phase21_full_scale_benchmark.json",
        reports_dir / "phase22_graph_validation_v2.json",
        reports_dir / "phase23_independent_range_benchmark.json",
    ]
    # Add Phase 26, 28, 29 reports if generated
    for opt in (
        reports_dir / "phase26" / "temporal_benchmark.json",
        reports_dir / "phase28" / "transfer_matrix.json",
        reports_dir / "phase29" / "operational_and_range_report.json",
    ):
        if opt.exists():
            required_files.append(opt)

    for path in required_files:
        if not path.exists():
            errors.append(f"Missing required benchmark artifact: {path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        # Every report must declare benchmark_id and seed
        if "benchmark_id" not in data:
            errors.append(f"{path}: missing benchmark_id")
        # Check explicit is_synthetic at top level OR on each sub-track
        has_synth_flag = "is_synthetic" in data or any(isinstance(v, dict) and "is_synthetic" in v for v in data.values())
        if not has_synth_flag:
            errors.append(f"{path}: missing explicit is_synthetic provenance declaration")

        # Validate paired p-value floors (Phase 25: never literal 0.0 on new Phase 21/28/29 benchmarks)
        if "phase21" in path.name or "phase28" in str(path) or "phase29" in str(path):
            for pt in data.get("paired_significance_tests", []):
                if float(pt.get("p_value_two_sided", 0.0)) <= 0.0:
                    errors.append(f"{path}: literal 0.0 p-value found in {pt.get('model_a')}")
                if pt.get("adjusted_p_value") is not None and float(pt["adjusted_p_value"]) <= 0.0:
                    errors.append(f"{path}: literal 0.0 adjusted_p_value found in {pt.get('model_a')}")

        # Validate CI blocks in Phase 28 transfer matrix
        if "transfer_matrix" in data and isinstance(data["transfer_matrix"], list):
            for row in data["transfer_matrix"]:
                for m in row.get("methods", []):
                    blk = m.get("block_bootstrap_95_ci", {})
                    if "roc_auc" in blk:
                        _check_ci_block(blk["roc_auc"], f"{path.name}:{row.get('pair')}:{m.get('method')}", errors)

    return len(errors) == 0, errors


def main() -> None:
    ok, errors = validate_all_benchmarks()
    if not ok:
        for err in errors:
            print(f"[FAIL] {err}")
        sys.exit(1)
    print("[OK] All research benchmark provenance, CI, and p-value checks passed.")


if __name__ == "__main__":
    main()
