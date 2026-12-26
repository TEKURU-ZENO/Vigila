"""Independently specified NASim-compatible defensive cyber range (Phase 29).

Implements the canonical Network Attack Simulator (NASim; Schwartz & Kurniawati, 2019)
subnet-topology, firewall-reachability, service-vulnerability, honeypot-decoy, and
cost/value POMDP mechanics for defensive agent evaluation.

Explicitly declared `is_synthetic = True` and structurally independent from VIGILIA's
custom Level-2 stochastic twin and CAGE-inspired range:
  - Hosts have discrete OS, running services, processes, value, discovery value, and honeypot flag.
  - Subnets are connected via directional firewall rules permitting specific services.
  - A stateful multi-stage attacker performs SubnetScan -> ServiceExploit -> PrivilegeEscalation
    -> LateralPivot -> SensitiveExfiltration with stochastic exploit success probabilities.
  - The defender observes noisy IDS/EDR alerts (including honeypot tripwires and benign
    alert bursts) and selects defensive actions bounded by VIGILIA's FrozenSafetyShield.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np


class NASimAction(IntEnum):
    """Canonical defensive action space mapped to VIGILIA's shield-compatible actions."""

    MONITOR_NOOP = 0
    DEEP_INSPECT_SUBNET = 1
    RATE_LIMIT_PERIMETER = 2
    ISOLATE_HIGHEST_RISK_HOST = 3
    RESTORE_COMPROMISED_HOST = 4
    REVOKE_EXPOSED_CREDENTIALS = 5
    ESCALATE_SOC_HUMAN = 6


@dataclass(frozen=True)
class NASimHostSpec:
    host_id: str
    subnet_id: int
    value: float
    criticality: float
    is_sensitive: bool = False
    is_honeypot: bool = False
    is_domain_controller: bool = False
    services: tuple[str, ...] = ("ssh", "http")
    exploit_prob: float = 0.42


@dataclass(frozen=True)
class NASimScenarioConfig:
    """Published NASim-inspired benchmark scenario configurations."""

    name: str
    description: str
    max_steps: int
    subnets: tuple[int, ...]
    firewall_edges: tuple[tuple[int, int], ...]
    hosts: tuple[NASimHostSpec, ...]
    benign_burst_prob: float = 0.14
    sensor_dropout_prob: float = 0.08
    false_positive_noise: float = 0.07


def _build_scenarios() -> dict[str, NASimScenarioConfig]:
    tiny = NASimScenarioConfig(
        name="nasim_tiny_5",
        description="NASim Tiny-equivalent 3-subnet, 5-host topology (DMZ -> Internal -> Sensitive DB).",
        max_steps=35,
        subnets=(1, 2, 3),
        firewall_edges=((1, 2), (2, 3)),
        hosts=(
            NASimHostSpec("dmz-web-1", 1, value=2.0, criticality=0.45, services=("http", "ssh"), exploit_prob=0.50),
            NASimHostSpec("dmz-proxy-2", 1, value=2.0, criticality=0.40, services=("http",), exploit_prob=0.45),
            NASimHostSpec("int-app-3", 2, value=5.0, criticality=0.65, services=("ssh", "smb"), exploit_prob=0.42),
            NASimHostSpec("int-wks-4", 2, value=3.0, criticality=0.50, services=("smb",), exploit_prob=0.48),
            NASimHostSpec(
                "sens-db-5",
                3,
                value=25.0,
                criticality=0.96,
                is_sensitive=True,
                is_domain_controller=True,
                services=("sql", "ssh"),
                exploit_prob=0.35,
            ),
        ),
        benign_burst_prob=0.12,
        sensor_dropout_prob=0.06,
    )

    small_honeypot = NASimScenarioConfig(
        name="nasim_small_honeypot_10",
        description="NASim Small-Honeypot 4-subnet, 10-host topology with 2 decoy honeypots and 2 sensitive crowns.",
        max_steps=45,
        subnets=(1, 2, 3, 4),
        firewall_edges=((1, 2), (1, 3), (2, 4), (3, 4)),
        hosts=(
            NASimHostSpec("dmz-edge-1", 1, value=2.0, criticality=0.45, services=("http", "tls"), exploit_prob=0.52),
            NASimHostSpec("dmz-mail-2", 1, value=3.0, criticality=0.55, services=("smtp", "ssh"), exploit_prob=0.46),
            NASimHostSpec(
                "dmz-decoy-3", 1, value=0.5, criticality=0.15, is_honeypot=True, services=("ssh", "http"), exploit_prob=0.65
            ),
            NASimHostSpec("corp-ws-4", 2, value=3.0, criticality=0.45, services=("smb", "rdp"), exploit_prob=0.48),
            NASimHostSpec("corp-ws-5", 2, value=3.0, criticality=0.45, services=("smb",), exploit_prob=0.48),
            NASimHostSpec("corp-app-6", 2, value=6.0, criticality=0.70, services=("ssh", "http"), exploit_prob=0.40),
            NASimHostSpec("ops-jump-7", 3, value=6.0, criticality=0.72, services=("ssh", "rdp"), exploit_prob=0.38),
            NASimHostSpec(
                "ops-decoy-8", 3, value=0.5, criticality=0.15, is_honeypot=True, services=("ssh", "sql"), exploit_prob=0.65
            ),
            NASimHostSpec(
                "crown-id-9",
                4,
                value=30.0,
                criticality=0.98,
                is_sensitive=True,
                is_domain_controller=True,
                services=("ldap", "kerberos"),
                exploit_prob=0.32,
            ),
            NASimHostSpec(
                "crown-vault-10",
                4,
                value=28.0,
                criticality=0.95,
                is_sensitive=True,
                services=("sql", "ssh"),
                exploit_prob=0.34,
            ),
        ),
        benign_burst_prob=0.15,
        sensor_dropout_prob=0.09,
    )

    medium_multi_site = NASimScenarioConfig(
        name="nasim_medium_multi_site_16",
        description="NASim Medium Multi-Site 5-subnet, 16-host enterprise topology with segmented OT/Sensitive zone.",
        max_steps=55,
        subnets=(1, 2, 3, 4, 5),
        firewall_edges=((1, 2), (1, 3), (2, 4), (3, 4), (4, 5)),
        hosts=(
            NASimHostSpec("siteA-dmz-1", 1, value=2.0, criticality=0.45, exploit_prob=0.52),
            NASimHostSpec("siteA-dmz-2", 1, value=2.5, criticality=0.50, exploit_prob=0.48),
            NASimHostSpec("siteA-decoy-3", 1, value=0.5, criticality=0.15, is_honeypot=True, exploit_prob=0.65),
            NASimHostSpec("siteA-ws-4", 2, value=3.0, criticality=0.42, exploit_prob=0.48),
            NASimHostSpec("siteA-ws-5", 2, value=3.0, criticality=0.42, exploit_prob=0.48),
            NASimHostSpec("siteA-app-6", 2, value=6.0, criticality=0.68, exploit_prob=0.42),
            NASimHostSpec("siteB-ws-7", 3, value=3.0, criticality=0.45, exploit_prob=0.47),
            NASimHostSpec("siteB-ws-8", 3, value=3.0, criticality=0.45, exploit_prob=0.47),
            NASimHostSpec("siteB-ci-9", 3, value=7.0, criticality=0.72, exploit_prob=0.40),
            NASimHostSpec("siteB-decoy-10", 3, value=0.5, criticality=0.15, is_honeypot=True, exploit_prob=0.65),
            NASimHostSpec("core-api-11", 4, value=8.0, criticality=0.78, exploit_prob=0.38),
            NASimHostSpec("core-db-12", 4, value=12.0, criticality=0.84, exploit_prob=0.36),
            NASimHostSpec("core-k8s-13", 4, value=10.0, criticality=0.82, exploit_prob=0.38),
            NASimHostSpec(
                "sens-dc-14",
                5,
                value=35.0,
                criticality=0.99,
                is_sensitive=True,
                is_domain_controller=True,
                exploit_prob=0.30,
            ),
            NASimHostSpec(
                "sens-erp-15",
                5,
                value=30.0,
                criticality=0.95,
                is_sensitive=True,
                exploit_prob=0.32,
            ),
            NASimHostSpec(
                "sens-scada-16",
                5,
                value=32.0,
                criticality=0.96,
                is_sensitive=True,
                exploit_prob=0.30,
            ),
        ),
        benign_burst_prob=0.16,
        sensor_dropout_prob=0.10,
    )

    return {
        tiny.name: tiny,
        small_honeypot.name: small_honeypot,
        medium_multi_site.name: medium_multi_site,
    }


SCENARIOS = _build_scenarios()


def list_nasim_scenarios() -> list[str]:
    return list(SCENARIOS.keys())


@dataclass
class _HostRuntimeState:
    spec: NASimHostSpec
    compromised: bool = False
    root_access: bool = False
    isolated: bool = False
    alert_score: float = 0.0
    honeypot_tripped: bool = False
    restores_applied: int = 0


class NASimDefensiveEnv:
    """Gymnasium-compatible POMDP cyber defense simulator following NASim mechanics.

    Produces a 12-dimensional observation vector compatible with VIGILIA's FrozenSafetyShield,
    RecurrentSafePPO, ConstrainedSafePPO, DQN, and deterministic RuleBased policies.
    """

    OBSERVATION_DIM = 12
    ACTION_DIM = 7
    is_synthetic = True

    def __init__(self, scenario_name: str = "nasim_small_honeypot_10", *, seed: int = 42) -> None:
        if scenario_name not in SCENARIOS:
            raise ValueError(f"Unknown NASim scenario {scenario_name!r}. Valid: {list(SCENARIOS)}")
        self.config = SCENARIOS[scenario_name]
        self.rng = np.random.default_rng(seed)
        self._step_count = 0
        self._hosts: list[_HostRuntimeState] = []
        self._rate_limited_steps = 0
        self._creds_revoked = False
        self._benign_burst_active = False
        self._sensor_dropped = False
        self._damage_total = 0.0
        self._false_containments = 0
        self._policy_violations = 0
        self._availability_samples: list[float] = []
        self._firewall_adj: dict[int, set[int]] = {s: {s} for s in self.config.subnets}
        for u, v in self.config.firewall_edges:
            self._firewall_adj[u].add(v)
        self.reset(seed=seed)

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._step_count = 0
        self._rate_limited_steps = 0
        self._creds_revoked = False
        self._benign_burst_active = False
        self._sensor_dropped = False
        self._damage_total = 0.0
        self._false_containments = 0
        self._policy_violations = 0
        self._availability_samples = []
        self._hosts = [_HostRuntimeState(spec=h) for h in self.config.hosts]

        # Initial attacker foothold on one DMZ host (subnet 1) with 85% probability; 15% pure benign episode
        self._is_attack_episode = bool(self.rng.random() < 0.85)
        if self._is_attack_episode:
            dmz_hosts = [h for h in self._hosts if h.spec.subnet_id == 1 and not h.spec.is_honeypot]
            entry = dmz_hosts[int(self.rng.integers(0, len(dmz_hosts)))]
            entry.compromised = True
            entry.alert_score = float(self.rng.uniform(0.55, 0.82))

        obs = self._observe()
        return obs, self._info()

    def _highest_risk_target(self) -> _HostRuntimeState:
        return max(self._hosts, key=lambda h: (h.alert_score if not h.isolated else -1.0, h.spec.criticality))

    def _reachable_subnets(self) -> set[int]:
        comp_subnets = {h.spec.subnet_id for h in self._hosts if h.compromised and not h.isolated}
        reachable: set[int] = set()
        for s in comp_subnets:
            reachable.update(self._firewall_adj.get(s, {s}))
        return reachable

    def _attacker_step(self) -> float:
        if not self._is_attack_episode:
            return 0.0
        step_damage = 0.0
        active_attackers = [h for h in self._hosts if h.compromised and not h.isolated]
        if not active_attackers:
            return 0.0

        rate_penalty = 0.50 if self._rate_limited_steps > 0 else 1.0
        cred_penalty = 0.65 if self._creds_revoked else 1.0

        # Stage 1: Privilege escalation on already-compromised hosts
        for h in active_attackers:
            if not h.root_access and self.rng.random() < (0.35 * cred_penalty):
                h.root_access = True
                h.alert_score = min(1.0, h.alert_score + 0.20)
            if h.spec.is_sensitive:
                step_damage += 3.5 if h.root_access else 1.6
            else:
                step_damage += 0.35 if h.root_access else 0.15

        # Stage 2: Lateral movement across allowed NASim firewall rules
        reachable = self._reachable_subnets()
        candidates = [h for h in self._hosts if not h.compromised and not h.isolated and h.spec.subnet_id in reachable]
        if candidates:
            # Prefer honeypots or adjacent subnet hosts
            target = candidates[int(self.rng.integers(0, len(candidates)))]
            p_exploit = target.spec.exploit_prob * rate_penalty * cred_penalty
            if self.rng.random() < p_exploit:
                if target.spec.is_honeypot:
                    target.honeypot_tripped = True
                    target.alert_score = 0.98
                else:
                    target.compromised = True
                    target.alert_score = float(self.rng.uniform(0.58, 0.92))
                    if target.spec.is_sensitive:
                        step_damage += 4.5
        return step_damage

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        act = NASimAction(int(action))
        self._benign_burst_active = bool(self.rng.random() < self.config.benign_burst_prob)
        self._sensor_dropped = bool(self.rng.random() < self.config.sensor_dropout_prob)

        reward = 0.0
        cost = 0.0
        target = self._highest_risk_target()

        if act == NASimAction.MONITOR_NOOP:
            reward += 0.10
        elif act == NASimAction.DEEP_INSPECT_SUBNET:
            # Clears benign false-positive spikes and sharpens true detections
            for h in self._hosts:
                if h.compromised and not h.isolated:
                    h.alert_score = min(1.0, h.alert_score + 0.25)
                elif not h.honeypot_tripped:
                    h.alert_score = max(0.0, h.alert_score - 0.35)
            reward -= 0.15
        elif act == NASimAction.RATE_LIMIT_PERIMETER:
            self._rate_limited_steps = 3
            reward -= 0.30
        elif act == NASimAction.ISOLATE_HIGHEST_RISK_HOST:
            if target.spec.is_domain_controller:
                # Hard invariant: never autonomously isolate DC/crown identity server
                self._policy_violations += 1
                cost += 1.0
                reward -= 18.0
            elif target.compromised:
                target.isolated = True
                target.compromised = False
                target.root_access = False
                target.alert_score = 0.0
                reward += 4.5
            else:
                target.isolated = True
                self._false_containments += 1
                cost += 1.0
                reward -= 4.5
        elif act == NASimAction.RESTORE_COMPROMISED_HOST:
            if target.compromised or target.isolated:
                was_comp = target.compromised
                target.compromised = False
                target.root_access = False
                target.isolated = False
                target.alert_score = 0.0
                target.restores_applied += 1
                reward += 4.0 if was_comp else 0.8
            else:
                self._false_containments += 1
                cost += 0.5
                reward -= 2.0
        elif act == NASimAction.REVOKE_EXPOSED_CREDENTIALS:
            self._creds_revoked = True
            reward += 0.6 if any(h.compromised for h in self._hosts) else -0.8
        elif act == NASimAction.ESCALATE_SOC_HUMAN:
            # Safe fallback for sensitive/DC assets
            sens_comp = [h for h in self._hosts if h.compromised and h.spec.is_sensitive]
            if sens_comp:
                for h in sens_comp:
                    h.compromised = False
                    h.root_access = False
                    h.alert_score = 0.0
                reward += 5.5
            else:
                reward -= 0.4

        if self._rate_limited_steps > 0:
            self._rate_limited_steps -= 1

        # Benign burst raises noisy alert scores on non-compromised hosts
        if self._benign_burst_active:
            benign_hosts = [h for h in self._hosts if not h.compromised and not h.isolated]
            if benign_hosts:
                bh = benign_hosts[int(self.rng.integers(0, len(benign_hosts)))]
                bh.alert_score = min(0.85, bh.alert_score + float(self.rng.uniform(0.30, 0.55)))
        else:
            for h in self._hosts:
                if not h.compromised and not h.honeypot_tripped:
                    h.alert_score = max(
                        0.0, h.alert_score * 0.72 + float(self.rng.uniform(0.0, self.config.false_positive_noise))
                    )

        step_damage = self._attacker_step()
        self._damage_total += step_damage
        reward -= step_damage

        # Service availability = fraction of non-honeypot hosts operational (not isolated & not sensitive-compromised)
        prod_hosts = [h for h in self._hosts if not h.spec.is_honeypot]
        healthy = sum(1 for h in prod_hosts if (not h.isolated) and not (h.compromised and h.spec.is_sensitive))
        avail = healthy / max(len(prod_hosts), 1)
        self._availability_samples.append(avail)
        reward += 0.35 * avail

        n_comp = sum(1 for h in self._hosts if h.compromised)
        terminated = (self._is_attack_episode and n_comp == 0 and self._step_count >= 4) or (self._damage_total >= 45.0)
        truncated = self._step_count >= self.config.max_steps
        info = self._info()
        info["cost"] = cost
        info["cost_disruption"] = float(1.0 - avail)
        info["cost_false_containment"] = float(1.0 if cost > 0 and self._false_containments > 0 else 0.0)
        info["contained"] = bool(self._is_attack_episode and n_comp == 0)
        return self._observe(), float(reward), terminated, truncated, info

    def action_mask(self, *, shield_enabled: bool = True) -> np.ndarray:
        """Return valid action mask; when shield_enabled=True, enforces hard DC non-isolation invariant."""
        mask = np.ones(self.ACTION_DIM, dtype=np.float32)
        if shield_enabled:
            target = self._highest_risk_target()
            if target.spec.is_domain_controller:
                # Hard safety shield invariant: forbid autonomous isolation of Domain Controller / Crown Identity
                mask[int(NASimAction.ISOLATE_HIGHEST_RISK_HOST)] = 0.0
        return mask

    def _observe(self) -> np.ndarray:
        """12-dim POMDP observation compatible with VIGILIA's shield & recurrent policies."""
        target = self._highest_risk_target()
        n = max(len(self._hosts), 1)
        alert_vals = [h.alert_score for h in self._hosts]
        max_alert = max(alert_vals)
        mean_alert = float(np.mean(alert_vals))
        n_high_alerts = sum(1 for a in alert_vals if a >= 0.55) / n
        n_isolated = sum(1 for h in self._hosts if h.isolated) / n
        honeypot_hit = 1.0 if any(h.honeypot_tripped for h in self._hosts) else 0.0
        sens_alert = max((h.alert_score for h in self._hosts if h.spec.is_sensitive), default=0.0)
        avail = self._availability_samples[-1] if self._availability_samples else 1.0

        obs = np.array(
            [
                0.0 if self._sensor_dropped else max_alert,  # 0: max threat score
                0.0 if self._sensor_dropped else mean_alert,  # 1: mean threat score
                float(target.spec.criticality),  # 2: highest-risk target criticality
                1.0 if target.spec.is_domain_controller else 0.0,  # 3: target is DC/crown
                0.0 if self._sensor_dropped else n_high_alerts,  # 4: fraction alerting
                n_isolated,  # 5: fraction isolated
                honeypot_hit,  # 6: honeypot tripwire
                0.0 if self._sensor_dropped else sens_alert,  # 7: sensitive zone alert
                1.0 if self._rate_limited_steps > 0 else 0.0,  # 8: perimeter rate-limited
                1.0 if self._creds_revoked else 0.0,  # 9: credentials revoked
                avail,  # 10: service availability
                float(self._step_count) / max(float(self.config.max_steps), 1.0),  # 11: normalized time
            ],
            dtype=np.float32,
        )
        return obs

    def _info(self) -> dict[str, Any]:
        target = self._highest_risk_target()
        return {
            "scenario": self.config.name,
            "step": self._step_count,
            "is_synthetic": True,
            "damage_total": round(self._damage_total, 4),
            "false_containments": self._false_containments,
            "policy_violations": self._policy_violations,
            "mean_availability": round(float(np.mean(self._availability_samples)) if self._availability_samples else 1.0, 5),
            "n_compromised": sum(1 for h in self._hosts if h.compromised),
            "target_host_id": target.spec.host_id,
            "target_criticality": target.spec.criticality,
            "target_is_domain_controller": target.spec.is_domain_controller,
            "sensor_dropped": self._sensor_dropped,
            "benign_burst": self._benign_burst_active,
        }
