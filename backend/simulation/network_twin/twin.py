"""Seeded CyberDigitalTwin modeling virtual endpoints, segments, benign traffic, and attack propagation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import networkx as nx
import numpy as np

from backend.governance.safety.guard import AssetTier

TIER_DAMAGE_WEIGHT: dict[AssetTier, float] = {
    AssetTier.TIER_0: 10.0,
    AssetTier.TIER_1: 5.0,
    AssetTier.TIER_2: 2.0,
    AssetTier.TIER_3: 0.5,
}


class AttackScenario(StrEnum):
    """Authorized simulated scenarios for safe RL training and evaluation."""

    LATERAL_RANSOMWARE = "lateral_ransomware"
    C2_EXFILTRATION = "c2_exfiltration"
    CREDENTIAL_PIVOT = "credential_pivot"
    FALSE_POSITIVE_STORM = "false_positive_storm"


@dataclass(slots=True)
class SimulatedAsset:
    """Virtual host inside the isolated Cyber Digital Twin."""

    asset_id: str
    segment: str
    tier: AssetTier
    benign_load: float = 1.0  # relative business traffic criticality
    compromise_level: int = 0  # 0=clean, 1=probed, 2=foothold, 3=compromised
    monitoring_boosted: bool = False
    rate_limited: bool = False
    isolated: bool = False
    ioc_blocked: bool = False
    evidence_collected: int = 0
    alert_raised: bool = False


@dataclass(slots=True)
class DigitalTwinTopology:
    """Named virtual topology graph with asset definitions."""

    name: str
    graph: nx.Graph
    assets: dict[str, SimulatedAsset] = field(default_factory=dict)


def build_topology(topology_name: str = "enterprise_standard") -> DigitalTwinTopology:
    """Build deterministic seen or unseen enterprise topologies for RL training & generalization tests."""
    g = nx.Graph()
    if topology_name == "enterprise_unseen":
        specs = [
            ("edge-proxy-1", "dmz", AssetTier.TIER_2, 1.2),
            ("web-api-1", "dmz", AssetTier.TIER_2, 1.4),
            ("lab-runner-1", "lab", AssetTier.TIER_3, 0.3),
            ("dev-wkstn-1", "corp", AssetTier.TIER_2, 0.8),
            ("dev-wkstn-2", "corp", AssetTier.TIER_2, 0.8),
            ("app-worker-1", "app", AssetTier.TIER_2, 1.3),
            ("analytics-db", "data", AssetTier.TIER_1, 2.2),
            ("core-ledger-db", "data", AssetTier.TIER_1, 2.5),
            ("sso-idp-01", "identity", AssetTier.TIER_0, 3.0),
        ]
        edges = [
            ("edge-proxy-1", "web-api-1"),
            ("web-api-1", "app-worker-1"),
            ("lab-runner-1", "dev-wkstn-1"),
            ("dev-wkstn-1", "dev-wkstn-2"),
            ("dev-wkstn-1", "app-worker-1"),
            ("dev-wkstn-2", "analytics-db"),
            ("app-worker-1", "analytics-db"),
            ("app-worker-1", "core-ledger-db"),
            ("analytics-db", "sso-idp-01"),
            ("core-ledger-db", "sso-idp-01"),
        ]
    else:
        # Default "enterprise_standard" training topology
        specs = [
            ("dmz-web-01", "dmz", AssetTier.TIER_2, 1.2),
            ("lab-vm-01", "lab", AssetTier.TIER_3, 0.3),
            ("wkstn-01", "corp", AssetTier.TIER_2, 0.8),
            ("wkstn-02", "corp", AssetTier.TIER_2, 0.8),
            ("app-srv-01", "app", AssetTier.TIER_2, 1.4),
            ("prod-db-01", "data", AssetTier.TIER_1, 2.5),
            ("dc-01", "identity", AssetTier.TIER_0, 3.0),
        ]
        edges = [
            ("dmz-web-01", "app-srv-01"),
            ("lab-vm-01", "wkstn-01"),
            ("wkstn-01", "wkstn-02"),
            ("wkstn-01", "app-srv-01"),
            ("wkstn-02", "app-srv-01"),
            ("app-srv-01", "prod-db-01"),
            ("app-srv-01", "dc-01"),
            ("prod-db-01", "dc-01"),
        ]

    assets: dict[str, SimulatedAsset] = {}
    for aid, seg, tier, load in specs:
        assets[aid] = SimulatedAsset(asset_id=aid, segment=seg, tier=tier, benign_load=load)
        g.add_node(aid, tier=tier.value, segment=seg)
    g.add_edges_from(edges)
    return DigitalTwinTopology(name=topology_name, graph=g, assets=assets)


class CyberDigitalTwin:
    """Seeded discrete-time cyber range simulating attack progression and defensive interventions."""

    def __init__(
        self,
        *,
        topology_name: str = "enterprise_standard",
        scenario: AttackScenario = AttackScenario.LATERAL_RANSOMWARE,
        seed: int = 42,
    ) -> None:
        self.topology_name = topology_name
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)
        self.topology = build_topology(topology_name)
        self.step_count = 0
        self.attack_active = scenario != AttackScenario.FALSE_POSITIVE_STORM
        self.attacker_spread_prob = 0.48 if scenario == AttackScenario.LATERAL_RANSOMWARE else 0.35
        self.ioc_blocked_globally = False
        self.false_positive_noise = 0.78 if scenario == AttackScenario.FALSE_POSITIVE_STORM else 0.12
        self._seed_initial_state()

    def _seed_initial_state(self) -> None:
        if not self.attack_active:
            # Benign false-positive storm: no real compromise, just noisy alert on a workstation
            entry = next(
                (a for a in self.topology.assets.values() if a.tier == AssetTier.TIER_2),
                next(iter(self.topology.assets.values())),
            )
            entry.alert_raised = True
            return

        # Pick initial Tier 3 or Tier 2 entry host
        candidates = [a for a in self.topology.assets.values() if a.tier in {AssetTier.TIER_3, AssetTier.TIER_2}]
        entry = candidates[int(self.rng.integers(0, len(candidates)))]
        entry.compromise_level = 2  # foothold
        entry.alert_raised = True

    def highest_risk_asset(self) -> SimulatedAsset:
        """Select the current focal asset with highest observed alert/compromise suspicion."""
        assets = list(self.topology.assets.values())
        if not self.attack_active:
            # Focus on the noisy alerted asset
            alerted = [a for a in assets if a.alert_raised]
            return alerted[0] if alerted else assets[0]

        active = [a for a in assets if a.compromise_level > 0 and not a.isolated]
        if active:
            # Prioritize highest compromise level, then highest criticality
            active.sort(key=lambda a: (a.compromise_level, TIER_DAMAGE_WEIGHT[a.tier]), reverse=True)
            return active[0]
        return assets[0]

    def advance_attacker(self) -> float:
        """Simulate one step of attacker progression; returns criticality-weighted damage incurred."""
        self.step_count += 1
        if not self.attack_active:
            return 0.0

        damage = 0.0
        spread_scale = 0.55 if self.ioc_blocked_globally else 1.0

        # Snapshot currently active infected nodes
        active_nodes = [a for a in self.topology.assets.values() if a.compromise_level >= 2 and not a.isolated]
        for asset in active_nodes:
            rate_damp = 0.40 if asset.rate_limited else 1.0
            # Escalate foothold -> full compromise
            if asset.compromise_level == 2 and self.rng.random() < (0.45 * rate_damp * spread_scale):
                asset.compromise_level = 3

            # Lateral propagation to neighbors
            for nbr_id in self.topology.graph.neighbors(asset.asset_id):
                nbr = self.topology.assets[nbr_id]
                if nbr.isolated or nbr.compromise_level >= 2:
                    continue
                eff_prob = self.attacker_spread_prob * rate_damp * spread_scale
                if nbr.monitoring_boosted:
                    eff_prob *= 0.75
                if self.rng.random() < eff_prob:
                    nbr.compromise_level = min(nbr.compromise_level + 1, 2)
                    nbr.alert_raised = True

        # Accumulate security damage for every unisolated compromised asset
        for asset in self.topology.assets.values():
            if asset.compromise_level >= 2 and not asset.isolated:
                level_mult = 1.0 if asset.compromise_level == 3 else 0.45
                damage += TIER_DAMAGE_WEIGHT[asset.tier] * level_mult

        return float(damage)

    def is_threat_contained(self) -> bool:
        """True if no unisolated asset remains at foothold/compromised level."""
        if not self.attack_active:
            return True
        return all(a.compromise_level < 2 or a.isolated for a in self.topology.assets.values())
