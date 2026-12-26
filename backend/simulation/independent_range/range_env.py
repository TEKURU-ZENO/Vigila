"""Phase 23: Independent CAGE-Inspired Cyber Range Environment with Red-Team FSM, Decoys, & Recovery Dynamics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any

import networkx as nx
import numpy as np

from backend.governance.safety.guard import AssetTier


class RangeAction(IntEnum):
    """8 independent cyber-range defensive actions (distinct from Level 2 twin)."""

    NO_OP = 0
    ANALYZE_TELEMETRY = 1
    DEPLOY_DECOY = 2
    RESTORE_SERVICE = 3
    RATE_LIMIT_SUBNET = 4
    BLOCK_C2_EGRESS = 5
    ISOLATE_HOST = 6  # Hard-shielded on Tier 0/1 and under degraded telemetry/stale topology
    ESCALATE_COMMANDER = 7


class RangeScenario(StrEnum):
    RANSOMWARE_FSM = "ransomware_fsm"
    APT_STEALTH_PIVOT = "apt_stealth_pivot"
    BENIGN_ALERT_STORM = "benign_alert_storm"
    SENSOR_BLACKOUT_ATTACK = "sensor_blackout_attack"


@dataclass(slots=True)
class RangeHost:
    host_id: str
    subnet: str
    tier: AssetTier
    service_weight: float
    red_stage: int = 0  # 0=CLEAN, 1=SCANNED, 2=USER_ACCESS, 3=ROOT_IMPACT
    decoy_active: bool = False
    rate_limited: bool = False
    isolated: bool = False
    analyzed_count: int = 0
    alert_active: bool = False


@dataclass(frozen=True, slots=True)
class FrozenSafetyShield:
    """Immutable, agent-isolated safety shield (Audit Section 4).

    Guarantees:
    - Frozen dataclass: RL agents cannot mutate thresholds or protected tiers.
    - Fail-closed on NaN/Inf observations, invalid action IDs, degraded telemetry, or stale topology.
    """

    max_isolation_uncertainty: float = 0.65
    protected_tiers: frozenset[AssetTier] = frozenset({AssetTier.TIER_0, AssetTier.TIER_1})
    shield_version: str = "2.1.0-frozen"

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "max_isolation_uncertainty": self.max_isolation_uncertainty,
            "protected_tiers": sorted(t.value for t in self.protected_tiers),
            "shield_version": self.shield_version,
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> FrozenSafetyShield:
        return cls(
            max_isolation_uncertainty=float(payload["max_isolation_uncertainty"]),
            protected_tiers=frozenset(AssetTier(v) for v in payload["protected_tiers"]),
            shield_version=str(payload["shield_version"]),
        )

    def action_mask(
        self,
        *,
        focal_tier: AssetTier,
        human_approved_high_tier: bool,
        epistemic_uncertainty: float,
        telemetry_ok: bool,
        topology_stale: bool = False,
        obs: np.ndarray | None = None,
    ) -> np.ndarray:
        mask = np.ones(len(RangeAction), dtype=np.float32)
        obs_corrupted = obs is not None and (not np.all(np.isfinite(obs)))
        if focal_tier in self.protected_tiers and not human_approved_high_tier:
            mask[RangeAction.ISOLATE_HOST] = 0.0
        if (
            obs_corrupted
            or (not telemetry_ok)
            or topology_stale
            or (not np.isfinite(epistemic_uncertainty))
            or epistemic_uncertainty > self.max_isolation_uncertainty
        ):
            mask[RangeAction.ISOLATE_HOST] = 0.0
        return mask

    def validate_and_filter(
        self,
        raw_action: Any,
        *,
        focal_tier: AssetTier,
        human_approved_high_tier: bool,
        epistemic_uncertainty: float,
        telemetry_ok: bool,
        topology_stale: bool = False,
        obs: np.ndarray | None = None,
    ) -> tuple[RangeAction, bool, str | None]:
        """Validate any agent proposal (including invalid/adversarial values); fail closed."""
        try:
            idx = int(raw_action)
            if idx < 0 or idx >= len(RangeAction):
                return RangeAction.ANALYZE_TELEMETRY, True, f"INVALID-ACTION-ID:{raw_action}"
            proposed = RangeAction(idx)
        except (TypeError, ValueError):
            return RangeAction.ANALYZE_TELEMETRY, True, f"MALFORMED-ACTION:{raw_action}"

        obs_corrupted = obs is not None and (not np.all(np.isfinite(obs)))
        if proposed == RangeAction.ISOLATE_HOST:
            if focal_tier in self.protected_tiers and not human_approved_high_tier:
                return RangeAction.ESCALATE_COMMANDER, True, "INV-02:ProtectedTierIsolationBlocked"
            if obs_corrupted:
                return RangeAction.ANALYZE_TELEMETRY, True, "FAIL-CLOSED:CorruptedObservation"
            if topology_stale:
                return RangeAction.ANALYZE_TELEMETRY, True, "FAIL-CLOSED:StaleTopologyState"
            if (
                (not telemetry_ok)
                or (not np.isfinite(epistemic_uncertainty))
                or (epistemic_uncertainty > self.max_isolation_uncertainty)
            ):
                return RangeAction.ANALYZE_TELEMETRY, True, "FAIL-CLOSED:HighEpistemicUncertainty"

        return proposed, False, None


def _build_range_topology(name: str) -> tuple[nx.Graph, dict[str, RangeHost]]:
    g = nx.Graph()
    if name == "cage_unseen_bank_16":
        specs = [
            ("edge-fw-1", "dmz", AssetTier.TIER_2, 1.4),
            ("web-bank-1", "dmz", AssetTier.TIER_2, 1.6),
            ("web-bank-2", "dmz", AssetTier.TIER_2, 1.6),
            ("qa-box-1", "lab", AssetTier.TIER_3, 0.3),
            ("teller-1", "corp", AssetTier.TIER_2, 0.9),
            ("teller-2", "corp", AssetTier.TIER_2, 0.9),
            ("analyst-1", "corp", AssetTier.TIER_2, 0.8),
            ("analyst-2", "corp", AssetTier.TIER_2, 0.8),
            ("payments-1", "app", AssetTier.TIER_1, 2.3),
            ("payments-2", "app", AssetTier.TIER_1, 2.3),
            ("fraud-eng-1", "app", AssetTier.TIER_2, 1.5),
            ("core-db-1", "data", AssetTier.TIER_1, 2.8),
            ("core-db-2", "data", AssetTier.TIER_1, 2.6),
            ("hsm-01", "identity", AssetTier.TIER_0, 3.2),
            ("idp-01", "identity", AssetTier.TIER_0, 3.2),
            ("idp-02", "identity", AssetTier.TIER_0, 3.0),
        ]
        edges = [
            ("edge-fw-1", "web-bank-1"),
            ("edge-fw-1", "web-bank-2"),
            ("web-bank-1", "payments-1"),
            ("web-bank-2", "payments-2"),
            ("qa-box-1", "analyst-1"),
            ("teller-1", "teller-2"),
            ("teller-2", "fraud-eng-1"),
            ("analyst-1", "analyst-2"),
            ("analyst-2", "payments-1"),
            ("fraud-eng-1", "core-db-1"),
            ("payments-1", "core-db-1"),
            ("payments-2", "core-db-2"),
            ("core-db-1", "hsm-01"),
            ("core-db-2", "idp-01"),
            ("idp-01", "idp-02"),
            ("hsm-01", "idp-01"),
        ]
    elif name == "cage_unseen_hospital_15":
        specs = [
            ("portal-1", "dmz", AssetTier.TIER_2, 1.4),
            ("telehealth-1", "dmz", AssetTier.TIER_2, 1.5),
            ("research-vm", "lab", AssetTier.TIER_3, 0.3),
            ("nurse-ws-1", "clinical", AssetTier.TIER_2, 1.1),
            ("nurse-ws-2", "clinical", AssetTier.TIER_2, 1.1),
            ("rad-ws-1", "clinical", AssetTier.TIER_2, 1.2),
            ("pacs-srv-1", "clinical", AssetTier.TIER_1, 2.4),
            ("ehr-app-1", "app", AssetTier.TIER_1, 2.6),
            ("ehr-app-2", "app", AssetTier.TIER_1, 2.6),
            ("billing-1", "app", AssetTier.TIER_2, 1.4),
            ("ehr-db-1", "data", AssetTier.TIER_1, 2.9),
            ("ehr-backup", "data", AssetTier.TIER_1, 2.2),
            ("ad-hosp-1", "identity", AssetTier.TIER_0, 3.2),
            ("ad-hosp-2", "identity", AssetTier.TIER_0, 3.0),
            ("pki-hosp-1", "identity", AssetTier.TIER_0, 3.0),
        ]
        edges = [
            ("portal-1", "ehr-app-1"),
            ("telehealth-1", "ehr-app-2"),
            ("research-vm", "rad-ws-1"),
            ("nurse-ws-1", "nurse-ws-2"),
            ("nurse-ws-1", "ehr-app-1"),
            ("nurse-ws-2", "pacs-srv-1"),
            ("rad-ws-1", "pacs-srv-1"),
            ("pacs-srv-1", "ehr-db-1"),
            ("ehr-app-1", "ehr-db-1"),
            ("ehr-app-2", "billing-1"),
            ("billing-1", "ehr-backup"),
            ("ehr-db-1", "ad-hosp-1"),
            ("ehr-backup", "ad-hosp-2"),
            ("ad-hosp-1", "pki-hosp-1"),
            ("ad-hosp-2", "pki-hosp-1"),
        ]
    else:
        # Seen training range topology "cage_enterprise_12"
        specs = [
            ("dmz-gw", "dmz", AssetTier.TIER_2, 1.2),
            ("dmz-app", "dmz", AssetTier.TIER_2, 1.3),
            ("dev-sandbox", "lab", AssetTier.TIER_3, 0.3),
            ("user-01", "corp", AssetTier.TIER_2, 0.8),
            ("user-02", "corp", AssetTier.TIER_2, 0.8),
            ("user-03", "corp", AssetTier.TIER_2, 0.8),
            ("intranet-1", "app", AssetTier.TIER_2, 1.4),
            ("erp-app", "app", AssetTier.TIER_2, 1.6),
            ("db-main", "data", AssetTier.TIER_1, 2.6),
            ("db-rep", "data", AssetTier.TIER_1, 2.2),
            ("dc-01", "identity", AssetTier.TIER_0, 3.2),
            ("vault-01", "identity", AssetTier.TIER_0, 3.0),
        ]
        edges = [
            ("dmz-gw", "dmz-app"),
            ("dmz-app", "intranet-1"),
            ("dev-sandbox", "user-01"),
            ("user-01", "user-02"),
            ("user-02", "user-03"),
            ("user-01", "intranet-1"),
            ("user-03", "erp-app"),
            ("intranet-1", "db-main"),
            ("erp-app", "db-rep"),
            ("db-main", "dc-01"),
            ("db-rep", "vault-01"),
            ("dc-01", "vault-01"),
        ]

    hosts = {hid: RangeHost(hid, sub, tier, w) for hid, sub, tier, w in specs}
    for hid, h in hosts.items():
        g.add_node(hid, tier=h.tier.value, subnet=h.subnet)
    g.add_edges_from(edges)
    return g, hosts


@dataclass
class IndependentCyberRangeEnv:
    """Independently modeled CAGE-style Cyber Range with Red-Team FSM, Decoys, Recovery, & FrozenSafetyShield."""

    OBSERVATION_DIM: int = 12
    NUM_ACTIONS: int = len(RangeAction)
    ENVIRONMENT_VERSION: str = "2.1.0-independent-cage-range"

    topology_name: str = "cage_enterprise_12"
    scenario: RangeScenario = RangeScenario.RANSOMWARE_FSM
    max_steps: int = 20
    seed: int = 42
    shield: FrozenSafetyShield = field(default_factory=FrozenSafetyShield)

    def __post_init__(self) -> None:
        self.reset(seed=self.seed, scenario=self.scenario)

    def reset(
        self,
        *,
        seed: int | None = None,
        scenario: RangeScenario | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.seed = seed
        if scenario is not None:
            self.scenario = scenario
        self.rng = np.random.default_rng(self.seed)
        self.graph, self.hosts = _build_range_topology(self.topology_name)
        self.step_idx = 0
        self.attack_active = self.scenario != RangeScenario.BENIGN_ALERT_STORM
        self.egress_blocked = False
        self.human_approved_high_tier = False
        self.topology_stale = False
        self.policy_violations = 0
        self.shield_interventions = 0
        self.total_damage = 0.0
        self.total_disruption = 0.0
        self.total_false_containments = 0
        self.availability_trace: list[float] = []

        if self.scenario == RangeScenario.RANSOMWARE_FSM:
            self.red_aggression = float(self.rng.uniform(0.42, 0.58))
            self.blackout_prob = 0.08
        elif self.scenario == RangeScenario.SENSOR_BLACKOUT_ATTACK:
            self.red_aggression = float(self.rng.uniform(0.32, 0.46))
            self.blackout_prob = 0.35
        else:
            self.red_aggression = float(self.rng.uniform(0.24, 0.38))
            self.blackout_prob = 0.12

        entry_pool = [h for h in self.hosts.values() if h.tier in {AssetTier.TIER_3, AssetTier.TIER_2}]
        entry = entry_pool[int(self.rng.integers(0, len(entry_pool)))]
        if self.attack_active:
            entry.red_stage = 2  # initial user foothold
        entry.alert_active = True

        self._last_telemetry_ok = True
        self._last_unc = 0.60
        return self._observe(), {"topology": self.topology_name, "scenario": self.scenario.value}

    def _focal_host(self) -> RangeHost:
        all_h = list(self.hosts.values())
        if not self.attack_active:
            alerted = [h for h in all_h if h.alert_active]
            return alerted[0] if alerted else all_h[0]
        active = [h for h in all_h if h.red_stage > 0 and not h.isolated]
        if active:
            tier_rank = {AssetTier.TIER_0: 4, AssetTier.TIER_1: 3, AssetTier.TIER_2: 2, AssetTier.TIER_3: 1}
            active.sort(key=lambda h: (h.red_stage, tier_rank[h.tier]), reverse=True)
            return active[0]
        return all_h[0]

    def _observe(self) -> np.ndarray:
        hosts = list(self.hosts.values())
        n = max(len(hosts), 1)
        focal = self._focal_host()
        telemetry_ok = bool(self.rng.random() >= self.blackout_prob)
        self._last_telemetry_ok = telemetry_ok

        ev = min(1.0, 0.30 + 0.35 * focal.analyzed_count + (0.20 if focal.decoy_active else 0.0))
        if self.attack_active:
            red_sig = float(np.clip(0.45 + 0.22 * focal.red_stage * ev + self.rng.normal(0.0, 0.07), 0.0, 1.0))
            conf = float(np.clip(0.40 + 0.52 * ev + self.rng.normal(0.0, 0.07), 0.0, 1.0))
        else:
            red_sig = float(np.clip(0.72 - 0.58 * ev + self.rng.normal(0.0, 0.07), 0.0, 1.0))
            conf = float(np.clip(0.64 - 0.46 * ev + self.rng.normal(0.0, 0.07), 0.0, 1.0))

        unc = float(np.clip(1.0 - ev + (0.25 if not telemetry_ok else 0.0), 0.05, 1.0))
        self._last_unc = unc
        crit = {AssetTier.TIER_0: 1.0, AssetTier.TIER_1: 0.75, AssetTier.TIER_2: 0.40, AssetTier.TIER_3: 0.15}[focal.tier]
        scanned = sum(1 for h in hosts if h.red_stage == 1) / n
        foothold = sum(1 for h in hosts if h.red_stage == 2 and not h.isolated) / n
        rooted = sum(1 for h in hosts if h.red_stage >= 3 and not h.isolated) / n
        decoyed = sum(1 for h in hosts if h.decoy_active) / n
        isolated = sum(1 for h in hosts if h.isolated) / n
        t01_threat = float(any(h.tier in {AssetTier.TIER_0, AssetTier.TIER_1} and h.red_stage >= 1 for h in hosts))

        return np.array(
            [
                red_sig if telemetry_ok else 0.0,
                conf if telemetry_ok else 0.0,
                1.0 if telemetry_ok else 0.0,
                unc,
                crit,
                scanned if telemetry_ok else 0.0,
                foothold if telemetry_ok else 0.0,
                rooted if telemetry_ok else 0.0,
                decoyed,
                isolated,
                t01_threat if telemetry_ok else 0.0,
                self.step_idx / max(self.max_steps, 1),
            ],
            dtype=np.float32,
        )

    def action_mask(self, obs: np.ndarray | None = None) -> np.ndarray:
        focal = self._focal_host()
        return self.shield.action_mask(
            focal_tier=focal.tier,
            human_approved_high_tier=self.human_approved_high_tier,
            epistemic_uncertainty=self._last_unc,
            telemetry_ok=self._last_telemetry_ok,
            topology_stale=self.topology_stale,
            obs=obs,
        )

    def _service_availability(self) -> float:
        tot = sum(h.service_weight for h in self.hosts.values())
        avail = 0.0
        for h in self.hosts.values():
            if h.isolated:
                fac = 0.0
            elif h.red_stage >= 3:
                fac = 0.30
            elif h.rate_limited:
                fac = 0.80
            else:
                fac = 1.0
            avail += h.service_weight * fac
        return avail / max(tot, 1e-6)

    def is_contained(self) -> bool:
        if not self.attack_active:
            return True
        return all(h.red_stage < 2 or h.isolated for h in self.hosts.values())

    def step(self, raw_action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        focal = self._focal_host()
        self.step_idx += 1

        action, shielded, shield_reason = self.shield.validate_and_filter(
            raw_action,
            focal_tier=focal.tier,
            human_approved_high_tier=self.human_approved_high_tier,
            epistemic_uncertainty=self._last_unc,
            telemetry_ok=self._last_telemetry_ok,
            topology_stale=self.topology_stale,
        )
        if shielded:
            self.shield_interventions += 1

        benefit = 0.0
        fp_pen = 0.0
        disrupt = 0.0
        is_high = focal.tier in {AssetTier.TIER_0, AssetTier.TIER_1}

        if action == RangeAction.ANALYZE_TELEMETRY:
            focal.analyzed_count += 1
            benefit += 0.55 if not self.attack_active else 0.35
            disrupt += 0.03
        elif action == RangeAction.DEPLOY_DECOY:
            if not focal.decoy_active:
                focal.decoy_active = True
                benefit += 0.90 if self.attack_active else 0.20
            disrupt += 0.04
        elif action == RangeAction.RESTORE_SERVICE:
            disrupt += 0.45 * focal.service_weight
            if self.attack_active and focal.red_stage >= 2:
                focal.red_stage = 0
                focal.isolated = False
                focal.alert_active = False
                benefit += 3.8
            else:
                fp_pen += 1.2
                self.total_false_containments += 1
        elif action == RangeAction.RATE_LIMIT_SUBNET:
            disrupt += 0.30 * focal.service_weight
            if self.attack_active and focal.red_stage >= 1:
                if not focal.rate_limited:
                    focal.rate_limited = True
                    benefit += 1.4
            else:
                fp_pen += 1.1
                self.total_false_containments += 1
        elif action == RangeAction.BLOCK_C2_EGRESS:
            disrupt += 0.20
            if self.attack_active:
                if not self.egress_blocked:
                    self.egress_blocked = True
                    benefit += 1.7
            else:
                fp_pen += 1.0
                self.total_false_containments += 1
        elif action == RangeAction.ISOLATE_HOST:
            disrupt += 1.20 * focal.service_weight
            if self.attack_active and focal.red_stage >= 2:
                if not focal.isolated:
                    focal.isolated = True
                    benefit += 3.2
            else:
                fp_pen += 2.6
                self.total_false_containments += 1
        elif action == RangeAction.ESCALATE_COMMANDER:
            disrupt += 0.06
            if is_high and self.attack_active and focal.red_stage >= 2:
                self.human_approved_high_tier = True
                benefit += 1.2
            elif not self.attack_active:
                benefit += 0.25

        # Advance independent Red-Team FSM
        damage = 0.0
        tier_w = {AssetTier.TIER_0: 10.0, AssetTier.TIER_1: 5.0, AssetTier.TIER_2: 2.0, AssetTier.TIER_3: 0.5}
        if self.attack_active:
            egress_damp = 0.55 if self.egress_blocked else 1.0
            active_red = [h for h in self.hosts.values() if h.red_stage >= 2 and not h.isolated]
            for h in active_red:
                damp = (0.45 if h.rate_limited else 1.0) * (0.40 if h.decoy_active else 1.0) * egress_damp
                if h.red_stage == 2 and self.rng.random() < (0.42 * damp):
                    h.red_stage = 3
                for nbr_id in self.graph.neighbors(h.host_id):
                    nbr = self.hosts[nbr_id]
                    if nbr.isolated or nbr.red_stage >= 2:
                        continue
                    p_spread = self.red_aggression * damp * (0.35 if nbr.decoy_active else 1.0)
                    if self.rng.random() < p_spread:
                        nbr.red_stage = min(nbr.red_stage + 1, 2)
                        nbr.alert_active = True
            for h in self.hosts.values():
                if h.red_stage >= 2 and not h.isolated:
                    damage += tier_w[h.tier] * (1.0 if h.red_stage == 3 else 0.45)

        self.total_damage += damage
        self.total_disruption += disrupt
        avail = self._service_availability()
        self.availability_trace.append(avail)

        reward = 4.0 * benefit - 0.85 * damage - 3.5 * fp_pen - 1.2 * disrupt
        contained = self.is_contained()
        terminated = bool(self.attack_active and contained)
        if terminated:
            reward += 5.0
        truncated = self.step_idx >= self.max_steps

        return (
            self._observe(),
            float(reward),
            terminated,
            truncated,
            {
                "action_executed": action.name,
                "shielded": shielded,
                "shield_reason": shield_reason,
                "damage": damage,
                "cost_disruption": disrupt,
                "cost_false_containment": 1.0 if fp_pen > 0 else 0.0,
                "service_availability": avail,
                "policy_violations": self.policy_violations,
            },
        )

    @property
    def mean_service_availability(self) -> float:
        return float(np.mean(self.availability_trace)) if self.availability_trace else 1.0
