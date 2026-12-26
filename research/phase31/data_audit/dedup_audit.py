"""Exact deduplication & prevalence-shift audit over canonical full-row DataFrames."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def audit_exact_duplicates(
    df: pd.DataFrame,
    *,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Audit exact duplicate rows on canonical feature columns without mutating the source DataFrame."""
    total = len(df)
    key_cols = [c for c in feature_columns if c in df.columns]
    # Fast vectorized hash over canonical feature columns (zero string concat overhead on 700k rows)
    row_hashes = pd.util.hash_pandas_object(df[key_cols], index=False).to_numpy(dtype=np.uint64)
    _, first_idx = np.unique(row_hashes, return_index=True)
    n_unique = int(len(first_idx))
    n_dups = int(total - n_unique)

    y_all = df["is_malicious"].to_numpy(dtype=int)
    y_uniq = y_all[np.sort(first_idx)]
    prev_before = float(np.mean(y_all)) if total else 0.0
    prev_after = float(np.mean(y_uniq)) if n_unique else 0.0

    return {
        "dedup_key_columns": key_cols,
        "rows_before_dedup": total,
        "exact_duplicate_rows": n_dups,
        "rows_after_dedup": n_unique,
        "duplicate_rate": round(n_dups / max(total, 1), 6),
        "malicious_prevalence_raw": round(prev_before, 6),
        "malicious_prevalence_dedup": round(prev_after, 6),
        "prevalence_shift_abs": round(abs(prev_after - prev_before), 6),
        "label_shift_detected": abs(prev_after - prev_before) >= 0.02,
    }
