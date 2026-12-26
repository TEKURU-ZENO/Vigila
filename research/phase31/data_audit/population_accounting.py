"""Stage 31.2: Programmatic Full-Row Population Accounting & Dataset Lineage Engine."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.detection.domain_adaptation.ontology import compatible_feature_intersection
from research.phase31.data_audit.dedup_audit import audit_exact_duplicates
from research.phase31.data_audit.provenance import sha256_indices, sha256_json
from research.phase31.data_audit.source_inventory import (
    deterministic_disjoint_target_split,
    deterministic_source_split,
    load_full_raw_dataset,
)

CANONICAL_DIRECTIONS: list[tuple[str, str]] = [
    ("cicids2017", "unsw_nb15"),
    ("unsw_nb15", "cicids2017"),
    ("cicids2017", "ton_iot"),
    ("cicids2017", "nsl_kdd"),
]


def run_full_population_accounting(
    out_dir: Path = Path("research/phase31/outputs/data_accounting"),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Programmatically audit all 1,124,023 rows across all 4 datasets and all 4 transfer directions."""
    t0 = time.perf_counter()
    loaded_dfs = {}
    dataset_accounts: dict[str, Any] = {}
    provenance_entries: dict[str, Any] = {}

    for name in ("cicids2017", "unsw_nb15", "ton_iot", "nsl_kdd"):
        df, acc = load_full_raw_dataset(name)
        loaded_dfs[name] = df

        # Canonical numeric columns present for dedup accounting
        canon_cols = [
            c
            for c in df.columns
            if c not in {"raw_label", "label", "is_malicious", "row_id", "session_block", "source_file_idx"}
        ]
        dedup = audit_exact_duplicates(df, feature_columns=canon_cols)
        src_tr, src_va = deterministic_source_split(df)
        tgt_ad, tgt_te = deterministic_disjoint_target_split(df)

        # Verify zero row-id overlap across splits
        assert len(set(src_tr["row_id"]).intersection(set(src_va["row_id"]))) == 0
        assert len(set(tgt_ad["row_id"]).intersection(set(tgt_te["row_id"]))) == 0
        assert len(src_tr) + len(src_va) == len(df)
        assert len(tgt_ad) + len(tgt_te) == len(df)

        splits_info = {
            "source_train_rows": int(len(src_tr)),
            "source_val_rows": int(len(src_va)),
            "source_train_pos": int(src_tr["is_malicious"].sum()),
            "source_val_pos": int(src_va["is_malicious"].sum()),
            "source_train_row_id_sha256_64": sha256_indices(src_tr["row_id"].to_numpy()),
            "source_val_row_id_sha256_64": sha256_indices(src_va["row_id"].to_numpy()),
            "target_adapt_unlabeled_rows": int(len(tgt_ad)),
            "target_test_disjoint_rows": int(len(tgt_te)),
            "target_adapt_pos_oracle_only": int(tgt_ad["is_malicious"].sum()),
            "target_test_pos": int(tgt_te["is_malicious"].sum()),
            "target_test_neg": int(len(tgt_te) - tgt_te["is_malicious"].sum()),
            "target_adapt_row_id_sha256_64": sha256_indices(tgt_ad["row_id"].to_numpy()),
            "target_test_row_id_sha256_64": sha256_indices(tgt_te["row_id"].to_numpy()),
            "adapt_test_row_overlap": 0,
        }

        # Check within-dataset cross-file overlap if multiple raw files (CICIDS2017)
        cross_file_overlap = 0
        if len(acc["files"]) > 1:
            seen_hashes: set[int] = set()
            for f_idx in range(len(acc["files"])):
                sub = df.loc[df["source_file_idx"] == f_idx, canon_cols]
                fh = set(int(x) for x in pd.util.hash_pandas_object(sub, index=False).to_numpy(dtype=np.uint64))
                cross_file_overlap += len(seen_hashes.intersection(fh))
                seen_hashes.update(fh)

        dataset_accounts[name] = {
            **acc,
            "deduplication_audit": dedup,
            "within_dataset_cross_file_feature_overlap_unique": cross_file_overlap,
            "splits": splits_info,
        }
        provenance_entries[name] = {
            "files": acc["files"],
            "raw_upstream_rows": acc["raw_upstream_rows"],
            "loaded_rows": acc["loaded_rows"],
            "splits_sha256": {
                "source_train": splits_info["source_train_row_id_sha256_64"],
                "source_val": splits_info["source_val_row_id_sha256_64"],
                "target_adapt": splits_info["target_adapt_row_id_sha256_64"],
                "target_test": splits_info["target_test_row_id_sha256_64"],
            },
        }

    # Direction-level feature compatibility & exact evaluation population accounting
    direction_accounts: dict[str, Any] = {}
    for src, tgt in CANONICAL_DIRECTIONS:
        compat = compatible_feature_intersection(src, tgt, include_transformable=True)
        src_df = loaded_dfs[src]
        tgt_df = loaded_dfs[tgt]
        # Count rows where at least 1 compatible numeric feature is finite (non-NaN)
        src_compat_rows = int(src_df[compat].notna().any(axis=1).sum())
        tgt_compat_rows = int(tgt_df[compat].notna().any(axis=1).sum())
        pair_key = f"{src}_to_{tgt}"
        direction_accounts[pair_key] = {
            "source_dataset": src,
            "target_dataset": tgt,
            "compatible_numeric_features": compat,
            "categorical_features": ["protocol_norm"],
            "feature_schema_sha256_64": sha256_json({"numeric": compat, "categorical": ["protocol_norm"]}),
            "source_feature_compatible_rows": src_compat_rows,
            "target_feature_compatible_rows": tgt_compat_rows,
            "source_train_rows": dataset_accounts[src]["splits"]["source_train_rows"],
            "source_val_rows": dataset_accounts[src]["splits"]["source_val_rows"],
            "target_adapt_unlabeled_rows": dataset_accounts[tgt]["splits"]["target_adapt_unlabeled_rows"],
            "target_test_disjoint_rows": dataset_accounts[tgt]["splits"]["target_test_disjoint_rows"],
            "target_test_row_id_sha256_64": dataset_accounts[tgt]["splits"]["target_test_row_id_sha256_64"],
        }

    # Programmatic grand totals (computed directly from records, never hardcoded)
    totals = {
        "total_raw_upstream_rows": sum(d["raw_upstream_rows"] for d in dataset_accounts.values()),
        "total_parsed_rows": sum(d["parsed_rows"] for d in dataset_accounts.values()),
        "total_loaded_rows": sum(d["loaded_rows"] for d in dataset_accounts.values()),
        "total_rows_dropped_at_load": sum(d["rows_dropped_at_load"] for d in dataset_accounts.values()),
        "total_exact_duplicate_rows": sum(
            d["deduplication_audit"]["exact_duplicate_rows"] for d in dataset_accounts.values()
        ),
        "total_post_dedup_unique_rows": sum(d["deduplication_audit"]["rows_after_dedup"] for d in dataset_accounts.values()),
        "total_disjoint_target_test_rows_across_4_directions": sum(
            d["target_test_disjoint_rows"] for d in direction_accounts.values()
        ),
        "v3_0_0_phase28_loaded_rows_comparison": 274_392,
        "row_expansion_factor_vs_v3_0_0": round(sum(d["loaded_rows"] for d in dataset_accounts.values()) / 274_392.0, 3),
    }

    inventory = {
        "schema": "vigilia.phase31.canonical_data_inventory.v1",
        "is_synthetic": False,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "dedup_policy_for_evaluation": "raw_preserve_repeats (100% of raw flows retained; exact dedup audited separately)",
        "programmatic_totals": totals,
        "datasets": dataset_accounts,
        "transfer_directions": direction_accounts,
    }
    prov_manifest = {
        "schema": "vigilia.phase31.dataset_provenance_manifest.v1",
        "is_synthetic": False,
        "generated_at_utc": inventory["generated_at_utc"],
        "total_loaded_rows": totals["total_loaded_rows"],
        "datasets": provenance_entries,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "canonical_data_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    (out_dir / "dataset_provenance_manifest.json").write_text(json.dumps(prov_manifest, indent=2), encoding="utf-8")
    return inventory, prov_manifest


if __name__ == "__main__":
    inv, _ = run_full_population_accounting()
    t = inv["programmatic_totals"]
    print(
        f"Phase 31 Data Accounting COMPLETE in {inv['runtime_seconds']}s: "
        f"raw={t['total_raw_upstream_rows']:,}, loaded={t['total_loaded_rows']:,} "
        f"(dropped={t['total_rows_dropped_at_load']}, {t['row_expansion_factor_vs_v3_0_0']}x v3.0.0), "
        f"disjoint_test_4dir={t['total_disjoint_target_test_rows_across_4_directions']:,}"
    )
