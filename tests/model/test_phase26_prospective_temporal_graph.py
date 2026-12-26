"""Phase 26 tests: authentic UTC timestamp ingestion, prospective cutoff isolation, and temporal artifacts."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest

from research.experiments.phase26_temporal.build_temporal_graph import build_prospective_window_dataset
from research.experiments.phase26_temporal.ingest_timestamps import parse_and_audit_timestamps
from research.experiments.phase26_temporal.run_temporal_benchmarks import generate_prospective_wall_clock_corpus


def test_parse_and_audit_timestamps_rejects_missing_column() -> None:
    """Must NEVER silently synthesize row-index timestamps when source data lacks a timestamp column."""
    df_no_ts = pd.DataFrame({"src_ip": ["10.0.0.1"], "dst_ip": ["10.0.0.2"], "bytes": [128]})
    with pytest.raises(ValueError, match="timestamp"):
        parse_and_audit_timestamps(
            df_no_ts,
            timestamp_column="timestamp",
            source_name="ton_iot_no_ts",
            source_sha256="0" * 64,
        )


def test_parse_and_audit_timestamps_detects_out_of_order_and_sorts_utc() -> None:
    df = pd.DataFrame(
        {
            "timestamp": [
                "2026-12-26T10:00:10Z",
                "2026-12-26T10:00:02Z",  # out-of-order
                "2026-12-26T10:00:05Z",
                "bad-ts",  # malformed
            ],
            "src_ip": ["10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.3"],
        }
    )
    cleaned, audit = parse_and_audit_timestamps(
        df,
        timestamp_column="timestamp",
        source_name="unit_test_stream",
        source_sha256="a" * 64,
    )
    assert audit.malformed_timestamps == 1
    assert audit.out_of_order_records >= 1
    assert len(cleaned) == 3
    ts_list = cleaned["timestamp_utc"].tolist()
    assert ts_list == sorted(ts_list)


def test_prospective_cutoff_prevents_future_edge_and_feature_leakage() -> None:
    raw_df, raw_sha = generate_prospective_wall_clock_corpus(seed=42)
    audited, _ = parse_and_audit_timestamps(
        raw_df,
        timestamp_column="timestamp",
        source_name="unit_prospective_corpus",
        source_sha256=raw_sha,
    )
    t_min = audited["timestamp_utc"].iloc[0]
    t_cut = t_min + timedelta(minutes=90)
    t_end = t_min + timedelta(minutes=150)

    data1, nodes1, _, _, audit1, _ = build_prospective_window_dataset(
        audited,
        cutoff_utc=t_cut,
        horizon_end_utc=t_end,
        snapshot_id="unit_snap_1",
    )
    assert audit1.passed is True
    assert audit1.future_edges_present == 0
    assert audit1.future_events_dropped > 0

    # Mutating future events (t > t_cut) MUST NOT change any historical node feature tensor!
    mutated = audited.copy()
    mutated.loc[mutated["timestamp_utc"] > t_cut, "bytes_sent"] = 999_999_999.0
    data2, nodes2, _, _, audit2, _ = build_prospective_window_dataset(
        mutated,
        cutoff_utc=t_cut,
        horizon_end_utc=t_end,
        snapshot_id="unit_snap_2",
    )
    assert audit2.passed is True
    assert nodes1 == nodes2
    assert (data1.x == data2.x).all()


def test_phase26_committed_artifacts_valid_and_honest() -> None:
    base = Path("research/reports/phase26")
    for fname in (
        "timestamp_audit.json",
        "temporal_split_manifest.json",
        "graph_leakage_audit.json",
        "temporal_benchmark.json",
    ):
        assert (base / fname).exists(), f"Missing Phase 26 artifact: {fname}"

    leak = json.loads((base / "graph_leakage_audit.json").read_text(encoding="utf-8"))
    assert leak["train_leakage_audit"]["passed"] is True
    assert leak["train_leakage_audit"]["future_edges_present"] == 0
    assert leak["test_leakage_audit"]["passed"] is True
    assert leak["test_leakage_audit"]["future_edges_present"] == 0

    bench = json.loads((base / "temporal_benchmark.json").read_text(encoding="utf-8"))
    assert bench["is_synthetic"] is True
    assert bench["leakage_audit_passed"] is True
    models = {m["model"] for m in bench["comparators"]}
    assert {
        "random_forest",
        "xgboost",
        "static_graphsage",
        "static_gat",
        "tgn_full_authentic_utc",
        "tgn_shuffled_timestamps",
    }.issubset(models)
