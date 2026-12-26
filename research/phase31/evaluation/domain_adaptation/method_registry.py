"""Stage 31.3: Registry of Phase 31 Domain Adaptation & Prior-Work Methods with Reproduction Fidelity."""

from __future__ import annotations

from typing import Any

METHOD_REGISTRY: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "regime": "ZERO_SHOT_DOMAIN_GENERALIZATION",
        "family": "classical_linear",
        "target_labels_used": False,
        "reproduction_fidelity": "UNIFIED_BASELINE",
    },
    "decision_tree": {
        "regime": "ZERO_SHOT_DOMAIN_GENERALIZATION",
        "family": "classical_tree",
        "target_labels_used": False,
        "reproduction_fidelity": "UNIFIED_BASELINE",
    },
    "random_forest": {
        "regime": "ZERO_SHOT_DOMAIN_GENERALIZATION",
        "family": "classical_ensemble",
        "target_labels_used": False,
        "reproduction_fidelity": "UNIFIED_BASELINE",
    },
    "linear_svm_calibrated": {
        "regime": "ZERO_SHOT_DOMAIN_GENERALIZATION",
        "family": "classical_margin",
        "target_labels_used": False,
        "reproduction_fidelity": "UNIFIED_BASELINE",
    },
    "hgb_source_only": {
        "regime": "ZERO_SHOT_DOMAIN_GENERALIZATION",
        "family": "gradient_boosting",
        "target_labels_used": False,
        "reproduction_fidelity": "PRIMARY_SOURCE_ONLY_CONTROL",
    },
    "xgboost": {
        "regime": "ZERO_SHOT_DOMAIN_GENERALIZATION",
        "family": "gradient_boosting",
        "target_labels_used": False,
        "reproduction_fidelity": "UNIFIED_BASELINE",
    },
    "neural_mlp": {
        "regime": "ZERO_SHOT_DOMAIN_GENERALIZATION",
        "family": "deep_tabular",
        "target_labels_used": False,
        "reproduction_fidelity": "UNIFIED_BASELINE",
    },
    "transformer_ids": {
        "regime": "ZERO_SHOT_DOMAIN_GENERALIZATION",
        "family": "deep_transformer",
        "target_labels_used": False,
        "reproduction_fidelity": "CONCEPTUAL_COMPARATOR_ONLY",
    },
    "isolation_forest": {
        "regime": "ZERO_SHOT_ANOMALY_DETECTION",
        "family": "unsupervised_anomaly",
        "target_labels_used": False,
        "reproduction_fidelity": "UNIFIED_BASELINE",
    },
    "domain_jitter_dg": {
        "regime": "ZERO_SHOT_DOMAIN_GENERALIZATION",
        "family": "domain_generalization",
        "target_labels_used": False,
        "reproduction_fidelity": "UNIFIED_BASELINE",
    },
    "coral_hgb": {
        "regime": "DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION",
        "family": "five_uda_canonical",
        "target_labels_used": False,
        "reproduction_fidelity": "CANONICAL_METHOD_EXACT",
    },
    "subspace_alignment_hgb": {
        "regime": "DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION",
        "family": "five_uda_canonical",
        "target_labels_used": False,
        "reproduction_fidelity": "CANONICAL_METHOD_EXACT",
    },
    "tca_hgb": {
        "regime": "DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION",
        "family": "five_uda_canonical",
        "target_labels_used": False,
        "reproduction_fidelity": "NYSTROEM_RKHS_SCALABLE_EXACT",
    },
    "jda_hgb": {
        "regime": "DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION",
        "family": "five_uda_canonical",
        "target_labels_used": False,
        "reproduction_fidelity": "NYSTROEM_RKHS_SCALABLE_EXACT",
    },
    "mmd_weighted_hgb": {
        "regime": "DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION",
        "family": "kernel_reweighting",
        "target_labels_used": False,
        "reproduction_fidelity": "CLASSICAL_MMD_REWEIGHTING_NOT_P02",
    },
    "dann_grl_nn": {
        "regime": "DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION",
        "family": "five_uda_canonical",
        "target_labels_used": False,
        "reproduction_fidelity": "CANONICAL_METHOD_EXACT",
    },
    "di_nids_dann_osvm": {
        "regime": "DISJOINT_UNSUPERVISED_DOMAIN_ADAPTATION",
        "family": "prior_work_di_nids",
        "target_labels_used": False,
        "reproduction_fidelity": "SCHEMA_ADAPTED_REPLICATION",
    },
    "target_supervised_oracle_hgb": {
        "regime": "TARGET_SUPERVISED_UPPER_BOUND",
        "family": "upper_bound_oracle",
        "target_labels_used": True,
        "reproduction_fidelity": "UPPER_BOUND_REFERENCE_ONLY",
    },
}
