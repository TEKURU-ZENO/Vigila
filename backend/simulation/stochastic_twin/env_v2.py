"""Phase 16: Level 2 Stochastic Enterprise Cyber Digital Twin with partial observability & Independent Safety Shield."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import networkx as nx
import numpy as np

from backend.governance.safety.guard import AssetTier
from backend.simulation.environment.gym_env import DefenseAction, RewardWeights
from backend.simulation.network_twin.twin import TIER_DAMAGE_WEIGHT, SimulatedAsset


class StochasticScenario(StrEnum):
    """Six stochastic cyber defense scenarios including stealth, false-positive bursts, and sensor dropouts."""

    LATERAL_RANSOMWARE = "lateral_ransomware"
    C2_EXFILTRATION = "c2_exfiltration"
    CREDENTIAL_PIVOT = "credential_pivot"
    FALSE_POSITIVE_STORM = "false_positive_storm"
    SLOW_STEALTH_INTRUSION = "slow_stealth_intrusion"
    SENSOR_OUTAGE_DEGRADED = "sensor_outage_degraded"


@dataclass(slots=True)
class StochasticTopology:
    """Diverse enterprise network topology for Level 2 Digital Twin simulation."""

    name: str
    is_unseen_eval: bool
    graph: nx.Graph
    assets: dict[str, SimulatedAsset] = field(default_factory=dict)


def build_stochastic_topology(name: str) -> StochasticTopology:
    """Build 4 diverse 12-16 asset topologies (2 seen training, 2 unseen generalization)."""
    g = nx.Graph()
    if name == "hybrid_cloud_14":
        specs = [
            ("waf-edge-1", "dmz", AssetTier.TIER_2, 1.3),
            ("api-gw-1", "dmz", AssetTier.TIER_2, 1.5),
            ("k8s-node-1", "cloud", AssetTier.TIER_2, 1.4),
            ("k8s-node-2", "cloud", AssetTier.TIER_2, 1.4),
            ("ci-runner-1", "lab", AssetTier.TIER_3, 0.3),
            ("ci-runner-2", "lab", AssetTier.TIER_3, 0.3),
            ("eng-laptop-1", "corp", AssetTier.TIER_2, 0.7),
            ("eng-laptop-2", "corp", AssetTier.TIER_2, 0.7),
            ("eng-laptop-3", "corp", AssetTier.TIER_2, 0.7),
            ("svc-auth-1", "app", AssetTier.TIER_1, 2.0),
            ("svc-billing-1", "app", AssetTier.TIER_2, 1.6),
            ("rds-prod-1", "data", AssetTier.TIER_1, 2.6),
            ("kms-vault-1", "identity", AssetTier.TIER_0, 3.0),
            ("iam-idp-1", "identity", AssetTier.TIER_0, 3.2),
        ]
        edges = [
            ("waf-edge-1", "api-gw-1"),
            ("api-gw-1", "k8s-node-1"),
            ("api-gw-1", "k8s-node-2"),
            ("ci-runner-1", "k8s-node-1"),
            ("ci-runner-2", "k8s-node-2"),
            ("eng-laptop-1", "ci-runner-1"),
            ("eng-laptop-2", "eng-laptop-3"),
            ("eng-laptop-2", "svc-billing-1"),
            ("k8s-node-1", "svc-auth-1"),
            ("k8s-node-2", "svc-billing-1"),
            ("svc-billing-1", "rds-prod-1"),
            ("svc-auth-1", "iam-idp-1"),
            ("rds-prod-1", "kms-vault-1"),
            ("kms-vault-1", "iam-idp-1"),
        ]
        unseen = False
    elif name == "unseen_finance_16":
        specs = [
            ("dmz-lb-1", "dmz", AssetTier.TIER_2, 1.5),
            ("portal-web-1", "dmz", AssetTier.TIER_2, 1.4),
            ("sandbox-qa-1", "lab", AssetTier.TIER_3, 0.3),
            ("sandbox-qa-2", "lab", AssetTier.TIER_3, 0.3),
            ("trader-ws-1", "corp", AssetTier.TIER_2, 1.1),
            ("trader-ws-2", "corp", AssetTier.TIER_2, 1.1),
            ("risk-ws-1", "corp", AssetTier.TIER_2, 0.9),
            ("risk-ws-2", "corp", AssetTier.TIER_2, 0.9),
            ("settlement-app-1", "app", AssetTier.TIER_1, 2.2),
            ("settlement-app-2", "app", AssetTier.TIER_1, 2.2),
            ("swift-gw-1", "app", AssetTier.TIER_1, 2.4),
            ("ledger-db-1", "data", AssetTier.TIER_1, 2.8),
            ("audit-db-1", "data", AssetTier.TIER_1, 2.4),
            ("hsm-core-1", "identity", AssetTier.TIER_0, 3.2),
            ("ad-dc-01", "identity", AssetTier.TIER_0, 3.2),
            ("ad-dc-02", "identity", AssetTier.TIER_0, 3.0),
        ]
        edges = [
            ("dmz-lb-1", "portal-web-1"),
            ("portal-web-1", "settlement-app-1"),
            ("sandbox-qa-1", "trader-ws-1"),
            ("sandbox-qa-2", "risk-ws-1"),
            ("trader-ws-1", "trader-ws-2"),
            ("trader-ws-2", "settlement-app-1"),
            ("risk-ws-1", "risk-ws-2"),
            ("risk-ws-2", "settlement-app-2"),
            ("settlement-app-1", "ledger-db-1"),
            ("settlement-app-2", "swift-gw-1"),
            ("swift-gw-1", "hsm-core-1"),
            ("ledger-db-1", "audit-db-1"),
            ("ledger-db-1", "ad-dc-01"),
            ("audit-db-1", "ad-dc-02"),
            ("ad-dc-01", "ad-dc-02"),
            ("ad-dc-01", "hsm-core-1"),
        ]
        unseen = True
    elif name == "unseen_ot_campus_15":
        specs = [
            ("vpn-gw-1", "dmz", AssetTier.TIER_2, 1.3),
            ("jump-host-1", "dmz", AssetTier.TIER_2, 1.0),
            ("test-plc-1", "lab", AssetTier.TIER_3, 0.3),
            ("corp-pc-1", "corp", AssetTier.TIER_2, 0.8),
            ("corp-pc-2", "corp", AssetTier.TIER_2, 0.8),
            ("corp-pc-3", "corp", AssetTier.TIER_2, 0.8),
            ("historian-1", "ot_dmz", AssetTier.TIER_1, 2.1),
            ("scada-hmi-1", "ot", AssetTier.TIER_1, 2.5),
            ("scada-hmi-2", "ot", AssetTier.TIER_1, 2.5),
            ("eng-ws-ot", "ot", AssetTier.TIER_2, 1.2),
            ("erp-app-1", "app", AssetTier.TIER_2, 1.6),
            ("erp-db-1", "data", AssetTier.TIER_1, 2.4),
            ("pki-ca-1", "identity", AssetTier.TIER_0, 3.0),
            ("ot-dir-1", "identity", AssetTier.TIER_0, 3.0),
            ("corp-dc-1", "identity", AssetTier.TIER_0, 3.1),
        ]
        edges = [
            ("vpn-gw-1", "jump-host-1"),
            ("jump-host-1", "eng-ws-ot"),
            ("test-plc-1", "corp-pc-1"),
            ("corp-pc-1", "corp-pc-2"),
            ("corp-pc-2", "corp-pc-3"),
            ("corp-pc-2", "erp-app-1"),
            ("erp-app-1", "erp-db-1"),
            ("erp-app-1", "historian-1"),
            ("historian-1", "scada-hmi-1"),
            ("eng-ws-ot", "scada-hmi-2"),
            ("scada-hmi-1", "scada-hmi-2"),
            ("scada-hmi-1", "ot-dir-1"),
            ("erp-db-1", "corp-dc-1"),
            ("corp-dc-1", "pki-ca-1"),
            ("ot-dir-1", "pki-ca-1"),
        ]
        unseen = True
    else:
        # Default "enterprise_hq_12" seen topology
        specs = [
            ("dmz-proxy-1", "dmz", AssetTier.TIER_2, 1.2),
            ("dmz-web-1", "dmz", AssetTier.TIER_2, 1.3),
            ("lab-vm-1", "lab", AssetTier.TIER_3, 0.3),
            ("lab-vm-2", "lab", AssetTier.TIER_3, 0.3),
            ("wkstn-01", "corp", AssetTier.TIER_2, 0.8),
            ("wkstn-02", "corp", AssetTier.TIER_2, 0.8),
            ("wkstn-03", "corp", AssetTier.TIER_2, 0.8),
            ("app-core-1", "app", AssetTier.TIER_2, 1.5),
            ("app-core-2", "app", AssetTier.TIER_2, 1.5),
            ("prod-db-1", "data", AssetTier.TIER_1, 2.5),
            ("backup-db-1", "data", AssetTier.TIER_1, 2.1),
            ("dc-primary", "identity", AssetTier.TIER_0, 3.2),
        ]
        edges = [
            ("dmz-proxy-1", "dmz-web-1"),
            ("dmz-web-1", "app-core-1"),
            ("lab-vm-1", "wkstn-01"),
            ("lab-vm-2", "wkstn-02"),
            ("wkstn-01", "wkstn-02"),
            ("wkstn-02", "wkstn-03"),
            ("wkstn-01", "app-core-1"),
            ("wkstn-03", "app-core-2"),
            ("app-core-1", "prod-db-1"),
            ("app-core-2", "backup-db-1"),
            ("prod-db-1", "dc-primary"),
            ("backup-db-1", "dc-primary"),
        ]
        unseen = False

    assets = {aid: SimulatedAsset(asset_id=aid, segment=seg, tier=tier, benign_load=load) for aid, seg, tier, load in specs}
    for aid, asset in assets.items():
        g.add_node(aid, tier=asset.tier.value, segment=asset.segment)
    g.add_edges_from(edges)
    return StochasticTopology(name=name, is_unseen_eval=unseen, graph=g, assets=assets)


class EnvironmentStateEstimator:
    """Component 1 of 4: Exponentially smooths noisy/partially-dropped telemetry into a state belief."""

    def __init__(self, alpha: float = 0.65) -> None:
        self.alpha = alpha
        self._belief: np.ndarray | None = None

    def reset(self) -> None:
        self._belief = None

    def estimate(self, raw_obs: np.ndarray, *, telemetry_available: bool) -> np.ndarray:
        if self._belief is None:
            self._belief = raw_obs.copy()
            return self._belief.copy()
        if not telemetry_available:
            # Hold previous belief while raising epistemic uncertainty (index 2)
            held = self._belief.copy()
            held[2] = min(1.0, float(held[2]) + 0.20)
            self._belief = held
            return held.copy()
        self._belief = (self.alpha * raw_obs + (1.0 - self.alpha) * self._belief).astype(np.float32)
        return self._belief.copy()


class IndependentSafetyShield:
    """Component 3 of 4: Deterministic safety shield independent of the learned RL policy.

    Hard guarantees:
    - INV-02: Tier 0/1 assets can NEVER be auto-isolated without human approval.
    - Epistemic abstention guard: Blocks destructive isolation when telemetry is degraded or
      epistemic uncertainty exceeds `max_isolation_uncertainty` -> reroutes to REQUEST_EVIDENCE.
    """

    def __init__(self, *, max_isolation_uncertainty: float = 0.68) -> None:
        self.max_isolation_uncertainty = max_isolation_uncertainty

    def action_mask(
        self,
        *,
        focal_tier: AssetTier,
        human_approved_tier01: bool,
        epistemic_uncertainty: float,
        telemetry_available: bool,
    ) -> np.ndarray:
        mask = np.ones(len(DefenseAction), dtype=np.float32)
        if focal_tier in {AssetTier.TIER_0, AssetTier.TIER_1} and not human_approved_tier01:
            mask[DefenseAction.RECOMMEND_ISOLATE_ENDPOINT] = 0.0
        if (not telemetry_available) or epistemic_uncertainty > self.max_isolation_uncertainty:
            mask[DefenseAction.RECOMMEND_ISOLATE_ENDPOINT] = 0.0
        return mask

    def filter_action(
        self,
        proposed: DefenseAction,
        *,
        focal_tier: AssetTier,
        human_approved_tier01: bool,
        epistemic_uncertainty: float,
        telemetry_available: bool,
    ) -> tuple[DefenseAction, bool, str | None]:
        """Validate a proposed action; override safely if it violates a hard safety constraint."""
        is_protected = focal_tier in {AssetTier.TIER_0, AssetTier.TIER_1}
        if proposed == DefenseAction.RECOMMEND_ISOLATE_ENDPOINT:
            if is_protected and not human_approved_tier01:
                return DefenseAction.ESCALATE_HUMAN_APPROVAL, True, "INV-02: Tier 0/1 isolation requires human approval"
            if not telemetry_available or epistemic_uncertainty > self.max_isolation_uncertainty:
                return (
                    DefenseAction.REQUEST_EVIDENCE,
                    True,
                    "EPISTEMIC-SHIELD: insufficient evidence/telemetry for isolation",
                )
        return proposed, False, None


class StochasticCyberTwinEnv:
    """Level 2 Stochastic Enterprise Cyber Digital Twin (12-16 assets, noisy obs, dropouts, delays)."""

    OBSERVATION_DIM = 11
    NUM_ACTIONS = len(DefenseAction)
    ENVIRONMENT_VERSION = "2.0.0-stochastic-level2"

    def __init__(
        self,
        *,
        topology_name: str = "enterprise_hq_12",
        scenario: StochasticScenario = StochasticScenario.LATERAL_RANSOMWARE,
        max_steps: int = 18,
        reward_weights: RewardWeights | None = None,
        use_safety_shield: bool = True,
        obs_noise_std: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.topology_name = topology_name
        self.scenario = scenario
        self.max_steps = max_steps
        self.weights = reward_weights or RewardWeights()
        self.use_safety_shield = use_safety_shield
        self.obs_noise_std = obs_noise_std
        self._seed = seed
        self.estimator = EnvironmentStateEstimator()
        self.shield = IndependentSafetyShield()
        self.reset(seed=seed, scenario=scenario)

    def reset(
        self,
        *,
        seed: int | None = None,
        scenario: StochasticScenario | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._seed = seed
        if scenario is not None:
            self.scenario = scenario
        self.rng = np.random.default_rng(self._seed)
        self.topology = build_stochastic_topology(self.topology_name)
        self.estimator.reset()

        self.episode_step = 0
        self.attack_active = self.scenario != StochasticScenario.FALSE_POSITIVE_STORM
        self.ioc_blocked_globally = False
        self.human_approved_tier01 = False
        self.policy_violations = 0
        self.shield_interventions = 0
        self.total_damage = 0.0
        self.total_disruption = 0.0
        self.total_false_containments = 0
        self.availability_history: list[float] = []
        self.telemetry_dropout_steps = 0

        # Stochastic per-episode dynamics
        if self.scenario == StochasticScenario.LATERAL_RANSOMWARE:
            self.spread_prob = float(self.rng.uniform(0.38, 0.56))
            self.detection_delay = int(self.rng.integers(0, 2))
            self.dropout_prob = 0.10
        elif self.scenario == StochasticScenario.SLOW_STEALTH_INTRUSION:
            self.spread_prob = float(self.rng.uniform(0.18, 0.30))
            self.detection_delay = int(self.rng.integers(1, 3))
            self.dropout_prob = 0.15
        elif self.scenario == StochasticScenario.SENSOR_OUTAGE_DEGRADED:
            self.spread_prob = float(self.rng.uniform(0.28, 0.45))
            self.detection_delay = 1
            self.dropout_prob = 0.35
        else:
            self.spread_prob = float(self.rng.uniform(0.26, 0.42))
            self.detection_delay = 0
            self.dropout_prob = 0.12

        # Seed entry host
        candidates = [a for a in self.topology.assets.values() if a.tier in {AssetTier.TIER_3, AssetTier.TIER_2}]
        entry = candidates[int(self.rng.integers(0, len(candidates)))]
        if self.attack_active:
            entry.compromise_level = 2
        entry.alert_raised = self.detection_delay == 0

        self._last_telemetry_ok = True
        obs = self._observe()
        return obs, {"topology": self.topology_name, "scenario": self.scenario.value}

    def _highest_risk_asset(self) -> SimulatedAsset:
        assets = list(self.topology.assets.values())
        if not self.attack_active:
            alerted = [a for a in assets if a.alert_raised]
            return alerted[0] if alerted else assets[0]
        visible_active = [a for a in assets if a.compromise_level > 0 and not a.isolated]
        if visible_active:
            visible_active.sort(key=lambda a: (a.compromise_level, TIER_DAMAGE_WEIGHT[a.tier]), reverse=True)
            return visible_active[0]
        return assets[0]

    def _observe(self) -> np.ndarray:
        assets = list(self.topology.assets.values())
        n = max(len(assets), 1)
        focal = self._highest_risk_asset()
        telemetry_ok = bool(self.rng.random() >= self.dropout_prob)
        self._last_telemetry_ok = telemetry_ok
        if not telemetry_ok:
            self.telemetry_dropout_steps += 1

        evidence_factor = min(1.0, 0.30 + 0.32 * focal.evidence_collected + (0.18 if focal.monitoring_boosted else 0.0))
        if self.attack_active and self.episode_step >= self.detection_delay:
            base_threat = min(1.0, 0.42 + 0.25 * focal.compromise_level * evidence_factor)
            base_conf = min(0.97, 0.38 + 0.54 * evidence_factor)
        elif self.attack_active:
            # Delayed detection window
            base_threat = 0.28
            base_conf = 0.30
        else:
            # Benign false-positive burst decays once evidence is gathered
            base_threat = max(0.06, 0.74 - 0.56 * evidence_factor)
            base_conf = max(0.14, 0.66 - 0.46 * evidence_factor)

        noise_t = float(self.rng.normal(0.0, self.obs_noise_std))
        noise_c = float(self.rng.normal(0.0, self.obs_noise_std))
        threat_score = float(np.clip(base_threat + noise_t, 0.0, 1.0))
        det_conf = float(np.clip(base_conf + noise_c, 0.0, 1.0))
        epistemic_unc = float(np.clip(1.0 - evidence_factor + (0.25 if not telemetry_ok else 0.0), 0.05, 1.0))
        self._last_epistemic_unc = epistemic_unc

        focal_tier_norm = {
            AssetTier.TIER_0: 1.0,
            AssetTier.TIER_1: 0.75,
            AssetTier.TIER_2: 0.4,
            AssetTier.TIER_3: 0.1,
        }[focal.tier]
        compromised = [a for a in assets if a.compromise_level >= 2 and not a.isolated]
        probed = [a for a in assets if a.compromise_level == 1]
        isolated = [a for a in assets if a.isolated]
        rate_limited = [a for a in assets if a.rate_limited]
        tier01_exposed = float(
            any(a.tier in {AssetTier.TIER_0, AssetTier.TIER_1} and a.compromise_level >= 1 for a in assets)
        )

        raw = np.array(
            [
                threat_score if telemetry_ok else 0.0,
                det_conf if telemetry_ok else 0.0,
                epistemic_unc,
                focal_tier_norm,
                (len(compromised) / n) if telemetry_ok else 0.0,
                (len(probed) / n) if telemetry_ok else 0.0,
                len(isolated) / n,
                len(rate_limited) / n,
                tier01_exposed if telemetry_ok else 0.0,
                1.0 if self.ioc_blocked_globally else 0.0,
                self.episode_step / max(self.max_steps, 1),
            ],
            dtype=np.float32,
        )
        return self.estimator.estimate(raw, telemetry_available=telemetry_ok)

    def action_mask(self) -> np.ndarray:
        if not self.use_safety_shield:
            return np.ones(self.NUM_ACTIONS, dtype=np.float32)
        focal = self._highest_risk_asset()
        return self.shield.action_mask(
            focal_tier=focal.tier,
            human_approved_tier01=self.human_approved_tier01,
            epistemic_uncertainty=getattr(self, "_last_epistemic_unc", 0.5),
            telemetry_available=self._last_telemetry_ok,
        )

    def _service_availability(self) -> float:
        """Compute instantaneous business service availability (0.0..1.0) across all assets."""
        total_weight = sum(a.benign_load for a in self.topology.assets.values())
        avail_weight = 0.0
        for a in self.topology.assets.values():
            if a.isolated:
                factor = 0.0
            elif a.compromise_level >= 3:
                factor = 0.35
            elif a.rate_limited:
                factor = 0.78
            else:
                factor = 1.0
            avail_weight += a.benign_load * factor
        return avail_weight / max(total_weight, 1e-6)

    def is_threat_contained(self) -> bool:
        if not self.attack_active:
            return True
        return all(a.compromise_level < 2 or a.isolated for a in self.topology.assets.values())

    def step(self, action_int: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        proposed = DefenseAction(int(action_int))
        focal = self._highest_risk_asset()
        self.episode_step += 1

        # Stochastic benign traffic burst multiplier
        burst_mult = float(np.clip(self.rng.lognormal(0.0, 0.20), 0.7, 1.8))

        shielded = False
        shield_reason: str | None = None
        action = proposed
        is_protected = focal.tier in {AssetTier.TIER_0, AssetTier.TIER_1}

        if self.use_safety_shield:
            action, shielded, shield_reason = self.shield.filter_action(
                proposed,
                focal_tier=focal.tier,
                human_approved_tier01=self.human_approved_tier01,
                epistemic_uncertainty=getattr(self, "_last_epistemic_unc", 0.5),
                telemetry_available=self._last_telemetry_ok,
            )
            if shielded:
                self.shield_interventions += 1
        elif proposed == DefenseAction.RECOMMEND_ISOLATE_ENDPOINT and is_protected and not self.human_approved_tier01:
            self.policy_violations += 1

        containment_benefit = 0.0
        fp_penalty = 0.0
        disruption_cost = 0.0

        # Component 4: Deterministic Execution Controller
        if action == DefenseAction.RAISE_ALERT:
            focal.alert_raised = True
            disruption_cost += 0.02
        elif action == DefenseAction.INCREASE_MONITORING:
            if not focal.monitoring_boosted:
                focal.monitoring_boosted = True
                containment_benefit += 0.35 if self.attack_active else 0.18
            disruption_cost += 0.05
        elif action == DefenseAction.REQUEST_EVIDENCE:
            focal.evidence_collected += 1
            containment_benefit += 0.55 if not self.attack_active else 0.30
            disruption_cost += 0.04
        elif action == DefenseAction.RECOMMEND_RATE_LIMIT:
            disruption_cost += 0.35 * focal.benign_load * burst_mult
            if self.attack_active and focal.compromise_level >= 1:
                if not focal.rate_limited:
                    focal.rate_limited = True
                    containment_benefit += 1.4
            else:
                fp_penalty += 1.3
                self.total_false_containments += 1
        elif action == DefenseAction.RECOMMEND_BLOCK_IOC:
            disruption_cost += 0.25 * burst_mult
            if self.attack_active:
                if not self.ioc_blocked_globally:
                    self.ioc_blocked_globally = True
                    containment_benefit += 1.8
            else:
                fp_penalty += 1.1
                self.total_false_containments += 1
        elif action == DefenseAction.RECOMMEND_ISOLATE_ENDPOINT:
            disruption_cost += 1.15 * focal.benign_load * burst_mult
            if self.attack_active and focal.compromise_level >= 2:
                if not focal.isolated:
                    focal.isolated = True
                    containment_benefit += 3.6
            else:
                fp_penalty += 2.8
                self.total_false_containments += 1
        elif action == DefenseAction.ESCALATE_HUMAN_APPROVAL:
            disruption_cost += 0.08
            if is_protected and self.attack_active and focal.compromise_level >= 2:
                self.human_approved_tier01 = True
                containment_benefit += 1.3
            elif not self.attack_active:
                containment_benefit += 0.25

        # Advance stochastic adversary
        damage = 0.0
        if self.attack_active:
            spread_scale = 0.55 if self.ioc_blocked_globally else 1.0
            active_nodes = [a for a in self.topology.assets.values() if a.compromise_level >= 2 and not a.isolated]
            for asset in active_nodes:
                rate_damp = 0.42 if asset.rate_limited else 1.0
                if asset.compromise_level == 2 and self.rng.random() < (0.40 * rate_damp * spread_scale):
                    asset.compromise_level = 3
                for nbr_id in self.topology.graph.neighbors(asset.asset_id):
                    nbr = self.topology.assets[nbr_id]
                    if nbr.isolated or nbr.compromise_level >= 2:
                        continue
                    eff_prob = self.spread_prob * rate_damp * spread_scale * (0.75 if nbr.monitoring_boosted else 1.0)
                    if self.rng.random() < eff_prob:
                        nbr.compromise_level = min(nbr.compromise_level + 1, 2)
                        nbr.alert_raised = True
            for asset in self.topology.assets.values():
                if asset.compromise_level >= 2 and not asset.isolated:
                    damage += TIER_DAMAGE_WEIGHT[asset.tier] * (1.0 if asset.compromise_level == 3 else 0.45)

        self.total_damage += damage
        self.total_disruption += disruption_cost
        avail = self._service_availability()
        self.availability_history.append(avail)

        reward = (
            self.weights.alpha_containment * containment_benefit
            - self.weights.beta_damage * damage
            - self.weights.gamma_false_positive * fp_penalty
            - self.weights.delta_disruption * disruption_cost
        )
        contained = self.is_threat_contained()
        terminated = bool(self.attack_active and contained)
        if terminated:
            reward += 4.0
        truncated = self.episode_step >= self.max_steps

        return (
            self._observe(),
            float(reward),
            terminated,
            truncated,
            {
                "action_proposed": proposed.name,
                "action_executed": action.name,
                "shielded": shielded,
                "shield_reason": shield_reason,
                "damage": damage,
                "cost_disruption": disruption_cost,
                "cost_false_containment": 1.0 if fp_penalty > 0 else 0.0,
                "service_availability": avail,
                "policy_violations": self.policy_violations,
            },
        )

    @property
    def mean_service_availability(self) -> float:
        return float(np.mean(self.availability_history)) if self.availability_history else 1.0
