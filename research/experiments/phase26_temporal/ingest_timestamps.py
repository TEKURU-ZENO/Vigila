"""Phase 26.1: Authentic UTC Timestamp Ingestion & Quality Audit (never fabricates row-index timestamps)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class TimestampAuditReport:
    """Machine-readable audit of authentic event timestamps from source records."""

    source_name: str
    source_sha256: str
    timestamp_column: str
    parser_version: str
    total_records: int
    valid_timestamps: int
    missing_timestamps: int
    malformed_timestamps: int
    duplicate_timestamps: int
    out_of_order_records: int
    min_timestamp_utc: str | None
    max_timestamp_utc: str | None
    authentic_wall_clock_verified: bool
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "source_sha256": self.source_sha256,
            "timestamp_column": self.timestamp_column,
            "parser_version": self.parser_version,
            "total_records": self.total_records,
            "valid_timestamps": self.valid_timestamps,
            "missing_timestamps": self.missing_timestamps,
            "malformed_timestamps": self.malformed_timestamps,
            "duplicate_timestamps": self.duplicate_timestamps,
            "out_of_order_records": self.out_of_order_records,
            "min_timestamp_utc": self.min_timestamp_utc,
            "max_timestamp_utc": self.max_timestamp_utc,
            "authentic_wall_clock_verified": self.authentic_wall_clock_verified,
            "notes": list(self.notes),
        }


def parse_and_audit_timestamps(
    df: pd.DataFrame,
    *,
    timestamp_column: str,
    source_name: str,
    source_sha256: str,
) -> tuple[pd.DataFrame, TimestampAuditReport]:
    """Strictly parse authentic UTC timestamps; reject datasets lacking a real timestamp column."""
    if timestamp_column not in df.columns:
        raise ValueError(
            f"Dataset '{source_name}' lacks authentic timestamp column '{timestamp_column}'. "
            "Phase 26 strictly prohibits fabricating wall-clock timestamps from row indices."
        )

    raw_col = df[timestamp_column]
    missing = int(raw_col.isna().sum() + (raw_col.astype(str).str.strip() == "").sum())
    parsed_list: list[datetime | None] = []
    malformed = 0

    for val in raw_col.tolist():
        if pd.isna(val) or str(val).strip() == "":
            parsed_list.append(None)
            continue
        try:
            if isinstance(val, (int, float)):
                dt = datetime.fromtimestamp(float(val), tz=UTC)
            elif isinstance(val, datetime):
                dt = val.astimezone(UTC) if val.tzinfo else val.replace(tzinfo=UTC)
            else:
                dt = datetime.fromisoformat(str(val).strip().replace("Z", "+00:00"))
                dt = dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
            parsed_list.append(dt)
        except Exception:
            malformed += 1
            parsed_list.append(None)

    valid_dts = [d for d in parsed_list if d is not None]
    out_of_order = sum(1 for i in range(1, len(valid_dts)) if valid_dts[i] < valid_dts[i - 1])
    dup_ts = len(valid_dts) - len(set(valid_dts))

    out_df = df.copy()
    out_df["original_timestamp_raw"] = raw_col.astype(str)
    out_df["timestamp_utc"] = parsed_list
    out_df = out_df[out_df["timestamp_utc"].notna()].copy()
    out_df = out_df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)

    audit = TimestampAuditReport(
        source_name=source_name,
        source_sha256=source_sha256,
        timestamp_column=timestamp_column,
        parser_version="phase26-utc-strict-v1.0.0",
        total_records=len(df),
        valid_timestamps=len(valid_dts),
        missing_timestamps=missing,
        malformed_timestamps=malformed,
        duplicate_timestamps=dup_ts,
        out_of_order_records=out_of_order,
        min_timestamp_utc=min(valid_dts).isoformat() if valid_dts else None,
        max_timestamp_utc=max(valid_dts).isoformat() if valid_dts else None,
        authentic_wall_clock_verified=len(valid_dts) > 0,
        notes=[
            "Original timestamp strings retained alongside normalized UTC datetime.",
            "Records sorted stably by event time after auditing out-of-order arrivals.",
        ],
    )
    return out_df, audit


def sha256_file_full(path: Path) -> str:
    """Compute complete 64-character hex SHA-256 digest."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
