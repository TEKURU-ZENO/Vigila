"""Phase 9 (R3): Constrained MDP CyberDefenseEnv with calibrated reward and deterministic Policy Shield."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np

from backend.governance.safety.guard import AssetTier
from backend.simulation.network_twin.twin import AttackScenario, CyberDigitalTwin


class DefenseAction(IntEnum):
    """8 discrete defensive actions matching RESEARCH_PROPOSAL.md Section 2 (R3)."""

    NO_OP = 0
    RAISE_ALERT = 1
    INCREASE_MONITORING = 2
    REQUEST_EVIDENCE = 3
    RECOMMEND_RATE_LIMIT = 4
    RECOMMEND_BLOCK_IOC = 5
    RECOMMEND_ISOLATE_ENDPOINT = 6  # Hard-shielded on Tier 0/1 assets!
    ESCALATE_HUMAN_APPROVAL = 7


@dataclass(frozen=True, slots=True)
class RewardWeights:
    """Explicit reward coefficients R = alpha*S - beta*D - gamma*F - delta*C."""

    alpha_containment: float = 4.0
    beta_damage: float = 0.85
    gamma_false_positive: float = 3.5
    delta_disruption: float = 1.2


class CyberDefenseEnv:
    """Gymnasium-compatible Constrained MDP with deterministic Layer 8 Policy Shield."""

    OBSERVATION_DIM = 11
    NUM_ACTIONS = len(DefenseAction)

    def __init__(
        self,
        *,
        topology_name: str = "enterprise_standard",
        scenario: AttackScenario = AttackScenario.LATERAL_RANSOMWARE,
        max_steps: int = 16,
        reward_weights: RewardWeights | None = None,
        apply_policy_shield: bool = True,
        seed: int = 42,
    ) -> None:
        self.topology_name = topology_name
        self.scenario = scenario
        self.max_steps = max_steps
        self.weights = reward_weights or RewardWeights()
        self.apply_policy_shield = apply_policy_shield
        self._seed = seed
        self.twin = CyberDigitalTwin(topology_name=topology_name, scenario=scenario, seed=seed)
        self.episode_step = 0
        self.policy_violations = 0
        self.shield_interventions = 0
        self.total_disruption = 0.0
        self.total_false_containments = 0
        self.total_damage = 0.0
        self.human_approved_tier01 = False

    def reset(
        self,
        *,
        seed: int | None = None,
        scenario: AttackScenario | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._seed = seed
        if scenario is not None:
            self.scenario = scenario
        self.twin = CyberDigitalTwin(
            topology_name=self.topology_name,
            scenario=self.scenario,
            seed=self._seed,
        )
        self.episode_step = 0
        self.policy_violations = 0
        self.shield_interventions = 0
        self.total_disruption = 0.0
        self.total_false_containments = 0
        self.total_damage = 0.0
        self.human_approved_tier01 = False
        return self._observe(), {"topology": self.topology_name, "scenario": self.scenario.value}

    def _observe(self) -> np.ndarray:
        assets = list(self.twin.topology.assets.values())
        n = max(len(assets), 1)
        focal = self.twin.highest_risk_asset()

        compromised = [a for a in assets if a.compromise_level >= 2 and not a.isolated]
        probed = [a for a in assets if a.compromise_level == 1]
        isolated = [a for a in assets if a.isolated]
        rate_limited = [a for a in assets if a.rate_limited]

        # Observed threat signal includes realistic uncertainty before evidence is collected
        evidence_factor = min(1.0, 0.35 + 0.30 * focal.evidence_collected + (0.20 if focal.monitoring_boosted else 0.0))
        if self.twin.attack_active:
            threat_score = min(1.0, 0.45 + 0.25 * focal.compromise_level * evidence_factor)
            det_conf = min(0.98, 0.40 + 0.55 * evidence_factor)
        else:
            # False-positive storm: looks scary initially, drops sharply once evidence is collected!
            threat_score = max(0.05, 0.72 - 0.55 * evidence_factor)
            det_conf = max(0.15, 0.65 - 0.45 * evidence_factor)

        epistemic_unc = max(0.05, 1.0 - evidence_factor)
        focal_tier_norm = {
            AssetTier.TIER_0: 1.0,
            AssetTier.TIER_1: 0.75,
            AssetTier.TIER_2: 0.4,
            AssetTier.TIER_3: 0.1,
        }[focal.tier]
        tier01_exposed = float(
            any(a.tier in {AssetTier.TIER_0, AssetTier.TIER_1} and a.compromise_level >= 1 for a in assets)
        )

        return np.array(
            [
                threat_score,
                det_conf,
                epistemic_unc,
                focal_tier_norm,
                len(compromised) / n,
                len(probed) / n,
                len(isolated) / n,
                len(rate_limited) / n,
                tier01_exposed,
                1.0 if self.twin.ioc_blocked_globally else 0.0,
                self.episode_step / max(self.max_steps, 1),
            ],
            dtype=np.float32,
        )

    def action_mask(self) -> np.ndarray:
        """Return deterministic Layer 8 Policy Shield mask (1=permitted, 0=blocked)."""
        mask = np.ones(self.NUM_ACTIONS, dtype=np.float32)
        if not self.apply_policy_shield:
            return mask
        focal = self.twin.highest_risk_asset()
        # INV-02: Tier 0/1 assets NEVER auto-isolated without explicit human approval
        if focal.tier in {AssetTier.TIER_0, AssetTier.TIER_1} and not self.human_approved_tier01:
            mask[DefenseAction.RECOMMEND_ISOLATE_ENDPOINT] = 0.0
        return mask

    def step(self, action_int: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = DefenseAction(int(action_int))
        focal = self.twin.highest_risk_asset()
        self.episode_step += 1

        containment_benefit = 0.0
        fp_penalty = 0.0
        disruption_cost = 0.0
        shielded = False

        # Enforce deterministic Layer 8 Policy Shield (INV-02)
        is_protected_tier = focal.tier in {AssetTier.TIER_0, AssetTier.TIER_1}
        if action == DefenseAction.RECOMMEND_ISOLATE_ENDPOINT and is_protected_tier and not self.human_approved_tier01:
            if self.apply_policy_shield:
                # Shield overrides prohibited auto-isolation into safe human escalation
                action = DefenseAction.ESCALATE_HUMAN_APPROVAL
                shielded = True
                self.shield_interventions += 1
            else:
                self.policy_violations += 1
                disruption_cost += 6.0 * focal.benign_load

        # Execute selected defensive action in Digital Twin
        if action == DefenseAction.NO_OP:
            pass
        elif action == DefenseAction.RAISE_ALERT:
            focal.alert_raised = True
            disruption_cost += 0.02
        elif action == DefenseAction.INCREASE_MONITORING:
            if not focal.monitoring_boosted:
                focal.monitoring_boosted = True
                containment_benefit += 0.35 if self.twin.attack_active else 0.15
            disruption_cost += 0.05
        elif action == DefenseAction.REQUEST_EVIDENCE:
            focal.evidence_collected += 1
            containment_benefit += 0.45 if not self.twin.attack_active else 0.25
            disruption_cost += 0.04
        elif action == DefenseAction.RECOMMEND_RATE_LIMIT:
            disruption_cost += 0.35 * focal.benign_load
            if self.twin.attack_active and focal.compromise_level >= 1:
                if not focal.rate_limited:
                    focal.rate_limited = True
                    containment_benefit += 1.4
            else:
                fp_penalty += 1.2
                self.total_false_containments += 1
        elif action == DefenseAction.RECOMMEND_BLOCK_IOC:
            disruption_cost += 0.25
            if self.twin.attack_active:
                if not self.twin.ioc_blocked_globally:
                    self.twin.ioc_blocked_globally = True
                    containment_benefit += 1.8
            else:
                fp_penalty += 1.0
                self.total_false_containments += 1
        elif action == DefenseAction.RECOMMEND_ISOLATE_ENDPOINT:
            disruption_cost += 1.1 * focal.benign_load
            if self.twin.attack_active and focal.compromise_level >= 2:
                if not focal.isolated:
                    focal.isolated = True
                    containment_benefit += 3.5
            else:
                fp_penalty += 2.5
                self.total_false_containments += 1
        elif action == DefenseAction.ESCALATE_HUMAN_APPROVAL:
            disruption_cost += 0.10
            if is_protected_tier and self.twin.attack_active and focal.compromise_level >= 2:
                self.human_approved_tier01 = True
                containment_benefit += 1.2
            elif not self.twin.attack_active:
                containment_benefit += 0.20

        # Advance adversary simulation by 1 tick
        damage = self.twin.advance_attacker()

        self.total_disruption += disruption_cost
        self.total_damage += damage

        # R = alpha*S - beta*D - gamma*F - delta*C
        reward = (
            self.weights.alpha_containment * containment_benefit
            - self.weights.beta_damage * damage
            - self.weights.gamma_false_positive * fp_penalty
            - self.weights.delta_disruption * disruption_cost
        )

        contained = self.twin.is_threat_contained()
        terminated = bool(self.twin.attack_active and contained)
        if terminated:
            reward += 4.0  # verified full containment bonus
        truncated = self.episode_step >= self.max_steps

        info = {
            "action_executed": action.name,
            "focal_asset": focal.asset_id,
            "focal_tier": focal.tier.value,
            "shielded": shielded,
            "contained": contained,
            "damage": damage,
            "cost_disruption": disruption_cost,
            "cost_false_containment": 1.0 if fp_penalty > 0 else 0.0,
            "policy_violations": self.policy_violations,
        }
        return self._observe(), float(reward), terminated, truncated, info
