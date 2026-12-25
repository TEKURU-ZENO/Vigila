"""Phase 3 tests: DatasetLoaders, LabelManager, Anti-Leakage Auditor, 4 Split Regimes, BehavioralProfiler, FeatureStore."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.api.schemas.common import AttackCategory, SourceType
from backend.api.schemas.telemetry import EventProvenance, VigiliaEvent
from backend.feature_engine.behavioral.profiler import BehavioralProfiler
from backend.feature_engine.datasets.feature_store import FeatureStore
from backend.feature_engine.datasets.loaders import DatasetLoader
from backend.feature_engine.datasets.splitter import DEFAULT_MODEL_FEATURES, DataSplitManager
from backend.feature_engine.datasets.taxonomy import LabelManager
from backend.feature_engine.extraction.extractor import FeatureExtractor
from backend.feature_engine.transformation.pipeline import PreprocessingPipeline
from backend.feature_engine.validation.validator import DataValidator
from scripts.dataset.generate_synthetic_datasets import (
    generate_cicids2017_csv,
    generate_cse_cic_ids2018_csv,
    generate_unsw_nb15_csv,
)


@pytest.mark.unit
def test_label_manager_maps_heterogeneous_dataset_labels() -> None:
    assert LabelManager.map_label("BENIGN") == AttackCategory.BENIGN
    assert LabelManager.map_label("SSH-Patator") == AttackCategory.BRUTEFORCE
    assert LabelManager.map_label("Infilteration") == AttackCategory.INFILTRATION
    assert LabelManager.map_label("Reconnaissance") == AttackCategory.PORTSCAN
    assert LabelManager.map_label("DDOS attack-HOIC") == AttackCategory.DDOS
    assert LabelManager.map_label("NeverSeenBeforeAttack") == AttackCategory.UNKNOWN_SUSPICIOUS


@pytest.mark.unit
def test_loaders_clean_inf_nan_duplicates_and_document_limitations(tmp_path: Path) -> None:
    cic_path = generate_cicids2017_csv(tmp_path / "cicids2017.csv", n_rows=200, seed=42)
    unsw_path = generate_unsw_nb15_csv(tmp_path / "unsw_nb15.csv", n_rows=150, seed=137)
    cic18_path = generate_cse_cic_ids2018_csv(
        tmp_path / "cse_cic_ids2018.csv", n_rows=150, seed=256
    )

    cic = DatasetLoader.load_csv("cicids2017", cic_path)
    assert cic.quality_report.infinite_values_before >= 1
    assert cic.quality_report.duplicate_rows_removed >= 1
    assert len(cic.limitations) >= 2
    assert len(cic.source_sha256) == 64
    assert not np.isinf(cic.dataframe["duration_sec"].fillna(0.0).to_numpy()).any()

    unsw = DatasetLoader.load_csv("unsw_nb15", unsw_path)
    assert AttackCategory.BENIGN.value in set(unsw.dataframe["label"])
    assert set(DEFAULT_MODEL_FEATURES).issubset(set(unsw.dataframe.columns))

    cic18 = DatasetLoader.load_csv("cse_cic_ids2018", cic18_path)
    assert "Infilteration" not in set(cic18.dataframe["label"])
    assert AttackCategory.INFILTRATION.value in set(cic18.dataframe["label"])


@pytest.mark.unit
def test_anti_leakage_auditor_detects_violations() -> None:
    base_ts = pd.date_range("2026-01-01", periods=10, freq="10s", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": base_ts,
            "src_ip": [f"10.0.0.{i}" for i in range(10)],
            "duration_sec": [float(i) for i in range(10)],
        }
    )

    # 1. Forbidden identifier column caught
    audit_id = DataValidator.audit_splits(
        train_df=df.iloc[:6],
        val_df=df.iloc[6:8],
        test_df=df.iloc[8:],
        feature_columns=["src_ip", "duration_sec"],
    )
    assert audit_id.passed is False
    assert "src_ip" in audit_id.forbidden_feature_columns_found

    # 2. Cross-split duplicate row caught (simulating leaky random split)
    leaky_test = pd.concat([df.iloc[8:], df.iloc[[0]]], ignore_index=True)
    audit_dup = DataValidator.audit_splits(
        train_df=df.iloc[:6],
        val_df=df.iloc[6:8],
        test_df=leaky_test,
        feature_columns=["duration_sec"],
        require_temporal_order=False,
    )
    assert audit_dup.passed is False
    assert audit_dup.exact_overlap_train_test >= 1

    # 3. Temporal inversion / violated embargo caught
    audit_time = DataValidator.audit_splits(
        train_df=df.iloc[5:],
        val_df=df.iloc[3:5],
        test_df=df.iloc[:3],
        feature_columns=["duration_sec"],
        min_embargo_seconds=30.0,
        require_temporal_order=True,
    )
    assert audit_time.passed is False
    assert audit_time.temporal_monotonicity_ok is False


@pytest.mark.unit
def test_all_four_split_regimes_and_feature_store_integrity(tmp_path: Path) -> None:
    cic_path = generate_cicids2017_csv(tmp_path / "cicids2017.csv", n_rows=320, seed=42)
    unsw_path = generate_unsw_nb15_csv(tmp_path / "unsw_nb15.csv", n_rows=200, seed=137)

    cic = DatasetLoader.load_csv("cicids2017", cic_path)
    unsw = DatasetLoader.load_csv("unsw_nb15", unsw_path)

    # Regime 1: In-distribution temporal split with 60s embargo
    s_temp = DataSplitManager.temporal_split(cic.dataframe, embargo_seconds=60.0)
    assert s_temp.leakage_audit.passed is True
    assert s_temp.leakage_audit.embargo_gap_seconds_observed is not None
    assert s_temp.leakage_audit.embargo_gap_seconds_observed >= 60.0

    # Regime 2: Scenario holdout
    scenarios = sorted(cic.dataframe["scenario"].unique().tolist())
    s_scen = DataSplitManager.scenario_holdout_split(
        cic.dataframe,
        val_scenarios=[scenarios[-2]],
        test_scenarios=[scenarios[-1]],
    )
    assert s_scen.leakage_audit.passed is True
    assert len(s_scen.test) > 0

    # Regime 3: Cross-dataset domain shift (CICIDS2017 -> UNSW-NB15)
    s_cross = DataSplitManager.cross_dataset_split(cic.dataframe, unsw.dataframe)
    assert s_cross.leakage_audit.passed is True
    assert set(s_cross.train["dataset_source"]) == {"cicids2017"}
    assert set(s_cross.test["dataset_source"]) == {"unsw_nb15"}

    # Regime 4: Leave-One-Attack-Out (LOAO)
    s_loao = DataSplitManager.leave_one_attack_out_split(
        cic.dataframe,
        held_out_attack=AttackCategory.BOTNET,
        embargo_seconds=30.0,
    )
    assert s_loao.leakage_audit.passed is True
    assert AttackCategory.BOTNET.value not in set(s_loao.train["label"])
    assert AttackCategory.BOTNET.value not in set(s_loao.val["label"])
    assert AttackCategory.BOTNET.value in set(s_loao.test["label"])

    # Materialize into FeatureStore, reload with SHA-256 verification, and confirm round-trip pipeline
    store = FeatureStore(tmp_path / "feature_store")
    stored = store.materialize_split(
        version_id="cicids2017_temporal_v1",
        loaded_dataset=cic,
        split=s_temp,
    )
    tr, va, te, manifest = store.load_version("cicids2017_temporal_v1")
    assert len(tr) == len(s_temp.train)
    assert len(va) == len(s_temp.val)
    assert len(te) == len(s_temp.test)
    assert manifest["leakage_audit"]["passed"] is True
    assert not tr[manifest["feature_columns"]].isna().any().any()

    # Reload persisted PreprocessingPipeline and confirm deterministic identical transform
    reloaded_pipe = PreprocessingPipeline.load(stored.pipeline_path)
    x_test_again = reloaded_pipe.transform(s_temp.test)
    np.testing.assert_allclose(
        x_test_again[manifest["feature_columns"]].to_numpy(),
        te[manifest["feature_columns"]].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    # Confirm FeatureStore detects tampered Parquet artifact
    stored.test_path.write_bytes(b"corrupted-parquet-bytes")
    with pytest.raises(ValueError, match="Integrity check failed"):
        store.load_version("cicids2017_temporal_v1")


@pytest.mark.unit
def test_streaming_feature_extractor_and_behavioral_profiler_fanout_anomaly() -> None:
    profiler = BehavioralProfiler(window_seconds=300, min_baseline_events=5)
    t0 = datetime(2026, 12, 26, 1, 0, 0, tzinfo=UTC)

    # Establish normal baseline: server_app_01 regularly contacts 2 known internal services
    for i in range(10):
        evt = VigiliaEvent(
            event_id=f"evt_base_{i:04d}",
            timestamp=t0 + timedelta(seconds=i * 5),
            source_type=SourceType.NETWORK,
            event_type="connection",
            source_entity="server_app_01",
            destination_entity=f"internal_svc_{i % 2}",
            protocol="TCP",
            features={
                "duration_sec": 0.5,
                "bytes_sent": 1000,
                "bytes_received": 2000,
                "dst_port": 443,
            },
            provenance=EventProvenance(collector="zeek", source_event_id=f"z_{i}"),
        )
        feats = FeatureExtractor.extract_from_event(evt)
        assert feats["total_bytes"] == 3000.0
        beh = profiler.observe_and_score(evt)

    assert beh.baseline_mature is True

    # Sudden anomalous spike: server contacts 15 unfamiliar external destinations with huge bytes
    last_beh = None
    for j in range(15):
        evt = VigiliaEvent(
            event_id=f"evt_anom_{j:04d}",
            timestamp=t0 + timedelta(seconds=60 + j),
            source_type=SourceType.NETWORK,
            event_type="connection",
            source_entity="server_app_01",
            destination_entity=f"unknown_ext_{j}.example",
            protocol="TCP",
            features={
                "duration_sec": 0.2,
                "bytes_sent": 500000,
                "bytes_received": 100,
                "dst_port": 8443,
            },
            provenance=EventProvenance(collector="zeek", source_event_id=f"za_{j}"),
        )
        last_beh = profiler.observe_and_score(evt)

    assert last_beh is not None
    assert last_beh.is_new_destination == 1.0
    assert last_beh.window_distinct_destinations >= 15
    assert last_beh.fanout_ratio_vs_baseline >= 3.0
    assert last_beh.bytes_z_score > 3.0
