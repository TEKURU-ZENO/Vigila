"""Phase 21-22 Tests: Expanded Dataset Partitions, New UDA/DG Baselines, P-Value Floor, G7-G11 & Real TON_IoT Graph."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.detection.domain_adaptation.methods import (
    SubspaceAlignmentAdapter,
    augment_source_domain_jitter,
)
from research.evaluation.bootstrap.resampling import paired_bootstrap_compare


def test_finite_sample_bootstrap_p_value_never_literal_zero() -> None:
    y = np.array([0] * 100 + [1] * 100, dtype=int)
    s_perfect = np.where(y == 1, 0.95, 0.05)
    s_random = np.full_like(s_perfect, 0.50)
    res = paired_bootstrap_compare(
        y, s_perfect, s_random, model_a="perfect", model_b="flat", metric_name="roc_auc", n_resamples=500, seed=42
    )
    # Phipson-Smyth finite-sample floor guarantees p > 0 even when every replicate favors model A
    assert res.p_value_two_sided > 0.0
    assert res.p_value_two_sided <= 0.005
    assert res.to_dict()["p_value_resolution_floor"] == round(1.0 / 501.0, 6)


def test_subspace_alignment_and_zero_shot_domain_jitter_baselines() -> None:
    rng = np.random.default_rng(7)
    x_src = rng.normal(0.0, 1.0, size=(150, 8))
    y_src = (x_src[:, 0] - x_src[:, 1] > 0.0).astype(int)
    x_tgt_unlabeled = rng.normal(1.5, 2.0, size=(120, 8))

    sa = SubspaceAlignmentAdapter(n_components=5).fit(x_src, x_tgt_unlabeled)
    assert sa.transform_source(x_src).shape == (150, 5)
    assert sa.transform_target(x_tgt_unlabeled).shape == (120, 5)

    x_aug, y_aug = augment_source_domain_jitter(x_src, y_src, n_views=2, seed=42)
    assert x_aug.shape == (450, 8)
    assert y_aug.shape == (450,)


def test_phase21_full_scale_partition_manifest_and_non_transductive_disjointness() -> None:
    manifest_p = Path("research/reports/phase21_data_partition_manifest.json")
    bench_p = Path("research/reports/phase21_full_scale_benchmark.json")
    assert manifest_p.exists() and bench_p.exists()

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    bench = json.loads(bench_p.read_text(encoding="utf-8"))
    assert bench["is_synthetic"] is False
    assert bench["dedup_mode"] == "raw_preserve_repeats"
    assert len(bench["transfer_matrix"]) == 6

    for pair_key, part in manifest["transfers"].items():
        assert part["target_labels_used_in_adaptation"] is False, pair_key
        assert part["target_partition"]["adapt_test_overlap_rows"] == 0, pair_key
        assert set(part["target_partition"]["adapt_blocks"]).isdisjoint(part["target_partition"]["test_blocks"])
        assert part["preprocessing_sha256"]

    # Every paired p-value must satisfy finite-sample floor > 0
    for pt in bench["paired_significance_tests"]:
        assert pt["p_value_two_sided"] > 0.0
        assert pt["adjusted_p_value"] > 0.0


def test_phase22_real_ton_iot_graph_and_g7_to_g11_shortcut_audits() -> None:
    p22 = Path("research/reports/phase22_graph_validation_v2.json")
    assert p22.exists()
    rep = json.loads(p22.read_text(encoding="utf-8"))

    audits = rep["synthetic_shortcut_audits_g7_g11"]
    assert audits["is_synthetic"] is True
    assert audits["G9_entity_identifier_permutation"]["identifier_shortcut_detected"] is False
    assert "G8_temporal_scrambling" in audits
    assert "G10_confounding_feature_ablation" in audits
    assert "G7_G11_independent_generator_peer_mesh_transfer" in audits

    real_g = rep["real_world_ton_iot_graph"]
    assert real_g["is_synthetic"] is False
    assert real_g["graph_nodes"] >= 50
    assert len(real_g["models"]) == 5
    roles = real_g["investigation_subgraph_role_breakdown"]["role_counts"]
    assert sum(roles.values()) >= 1
