"""AssetExposureAnalyzer computing graph reachability and Tier 0–3 weighted blast radius."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx

from backend.governance.safety.guard import AssetTier
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph

TIER_CRITICALITY_WEIGHT: dict[AssetTier, float] = {
    AssetTier.TIER_0: 4.0,
    AssetTier.TIER_1: 2.5,
    AssetTier.TIER_2: 1.5,
    AssetTier.TIER_3: 1.0,
}


@dataclass(frozen=True, slots=True)
class AssetExposureEstimate:
    """Estimated exposure of a downstream asset reachable from a compromised/alerted entity."""

    asset_id: str
    asset_tier: AssetTier
    min_hops: int
    shortest_path: list[str]
    exposure_probability: float
    exposure_lower_ci: float
    exposure_upper_ci: float
    weighted_risk_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "asset_tier": self.asset_tier.value,
            "min_hops": self.min_hops,
            "shortest_path": self.shortest_path,
            "exposure_probability": round(self.exposure_probability, 4),
            "uncertainty_interval_90": [round(self.exposure_lower_ci, 4), round(self.exposure_upper_ci, 4)],
            "weighted_risk_score": round(self.weighted_risk_score, 4),
        }


class AssetExposureAnalyzer:
    """Computes criticality-weighted blast radius and exposure uncertainty over TemporalCyberGraph."""

    def __init__(self, *, hop_decay: float = 0.58) -> None:
        self.hop_decay = hop_decay

    def analyze_exposure(
        self,
        cyber_graph: TemporalCyberGraph,
        *,
        compromised_entities: list[str],
        asset_tiers: dict[str, AssetTier] | None = None,
        max_hops: int = 3,
    ) -> list[AssetExposureEstimate]:
        """Estimate reachability and exposure probability with explicit uncertainty intervals."""
        tiers = asset_tiers or {}
        undirected = cyber_graph.graph.to_undirected()

        resolved_seeds: list[str] = []
        for raw in compromised_entities:
            if raw in cyber_graph.nodes_meta:
                resolved_seeds.append(raw)
            else:
                cid, _ = cyber_graph.resolver.resolve(raw)
                if cid in cyber_graph.nodes_meta:
                    resolved_seeds.append(cid)

        best_path: dict[str, list[str]] = {}
        for seed in resolved_seeds:
            if seed not in undirected:
                continue
            lengths = nx.single_source_shortest_path(undirected, seed, cutoff=max_hops)
            for target, path in lengths.items():
                if target in resolved_seeds:
                    continue
                if target not in best_path or len(path) < len(best_path[target]):
                    best_path[target] = path

        estimates: list[AssetExposureEstimate] = []
        for target_id, path in best_path.items():
            meta = cyber_graph.nodes_meta.get(target_id)
            if meta is None or meta.node_type.value not in {"Endpoint", "Application", "IPAddress"}:
                continue
            hops = max(len(path) - 1, 1)

            # Resolve asset tier from registry map or node properties (default TIER_2)
            raw_tier = tiers.get(target_id) or tiers.get(target_id.split(":", 1)[-1])
            if raw_tier is None:
                prop_tier = meta.properties.get("asset_tier")
                raw_tier = AssetTier(prop_tier) if prop_tier in {t.value for t in AssetTier} else AssetTier.TIER_2

            base_prob = min(0.95, (self.hop_decay**hops) * (0.7 + 0.3 * max(meta.risk_score, 0.25)))
            # Epistemic uncertainty widens with graph hop distance
            half_width = min(0.35, 0.08 * hops + 0.05)
            lo = max(0.0, base_prob - half_width)
            hi = min(1.0, base_prob + half_width)

            crit_weight = TIER_CRITICALITY_WEIGHT[raw_tier]
            weighted_risk = min(1.0, (base_prob * crit_weight) / 4.0)

            estimates.append(
                AssetExposureEstimate(
                    asset_id=target_id,
                    asset_tier=raw_tier,
                    min_hops=hops,
                    shortest_path=path,
                    exposure_probability=base_prob,
                    exposure_lower_ci=lo,
                    exposure_upper_ci=hi,
                    weighted_risk_score=weighted_risk,
                )
            )

        estimates.sort(key=lambda e: (-e.weighted_risk_score, e.min_hops, e.asset_id))
        return estimates
