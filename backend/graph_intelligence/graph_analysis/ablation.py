"""Phase 6 (R2): Graph ablation study comparing Static GraphSAGE, GAT, HeteroGNN, and TGN."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from backend.detection.evaluation import DetectionEvaluator
from backend.graph_intelligence.entity_resolution.resolver import EdgeType
from backend.graph_intelligence.gnn.models import GraphThreatTrainer
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph


def run_graph_ablation_suite(
    cyber_graph: TemporalCyberGraph,
    y_node_binary: np.ndarray,
    *,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    epochs: int = 35,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run controlled graph ablations: Static vs Temporal GNN, no-timestamp, and edge-type removal."""
    configs: list[tuple[str, str, bool, set[EdgeType] | None]] = [
        ("static_graphsage_no_ts", "graphsage", False, None),
        ("static_gat_no_ts", "gat", False, None),
        ("hetero_gnn_with_ts", "hetero", True, None),
        ("tgn_full_temporal", "tgn", True, None),
        ("tgn_ablation_no_timestamps", "tgn", False, None),
        ("tgn_ablation_no_dns_edges", "tgn", True, {EdgeType.RESOLVED_TO}),
    ]

    results: list[dict[str, Any]] = []
    for run_label, arch, include_ts, excl_edges in configs:
        t_build0 = time.perf_counter()
        data, node_ids = cyber_graph.to_pyg_data(
            include_timestamps=include_ts,
            excluded_edge_types=excl_edges,
        )
        build_ms = (time.perf_counter() - t_build0) * 1000.0

        trainer = GraphThreatTrainer(architecture=arch, seed=seed)
        t_train0 = time.perf_counter()
        trainer.fit_node_classifier(data, y_node_binary, train_mask=train_mask, epochs=epochs)
        train_ms = (time.perf_counter() - t_train0) * 1000.0

        t_inf0 = time.perf_counter()
        assessment = trainer.score_graph(data, node_ids)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        scores = np.array([assessment.node_scores[nid] for nid in node_ids], dtype=np.float64)
        metrics = DetectionEvaluator.evaluate_binary(
            model_name=run_label,
            y_true_binary=y_node_binary[test_mask],
            malicious_scores=scores[test_mask],
        )
        entry = metrics.to_dict()
        entry.update(
            {
                "architecture": arch,
                "include_timestamps": include_ts,
                "excluded_edge_types": [e.value for e in (excl_edges or set())],
                "graph_build_ms": round(build_ms, 2),
                "train_ms": round(train_ms, 2),
                "inference_ms": round(inf_ms, 2),
            }
        )
        results.append(entry)

    return results
