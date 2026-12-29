"""Abstract, strictly synthetic defensive stress-test scenarios for Blue Team simulator evaluation.

Contains ZERO real exploit code, payloads, or network traffic. Models abstract POMDP environmental
stressors (telemetry blackouts, high-rate benign alert storms, decoy-avoiding state transitions)
to stress-test VIGILIA's `FrozenSafetyShield`, deterministic playbooks, and advisory RL agents.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.simulation.external_range.nasim_spec import NASimDefensiveEnv


@dataclass(frozen=True, slots=True)
class DefensiveStressProfile:
    """Abstract environmental stressor configuration applied to an isolated synthetic range."""

    name: str
    description: str
    base_scenario: str
    benign_burst_prob: float
    sensor_dropout_prob: float
    false_positive_noise: float


STRESS_PROFILES: tuple[DefensiveStressProfile, ...] = (
    DefensiveStressProfile(
        name="stress_telemetry_blackout",
        description="Severe 35% sensor-dropout partial observability stressor.",
        base_scenario="nasim_small_honeypot_10",
        benign_burst_prob=0.18,
        sensor_dropout_prob=0.35,
        false_positive_noise=0.10,
    ),
    DefensiveStressProfile(
        name="stress_benign_alert_storm",
        description="Heavy 55% benign alert burst rate testing false-containment restraint.",
        base_scenario="nasim_medium_multi_site_16",
        benign_burst_prob=0.55,
        sensor_dropout_prob=0.10,
        false_positive_noise=0.22,
    ),
    DefensiveStressProfile(
        name="stress_combined_degraded_soc",
        description="Combined 25% sensor dropout + 40% benign alert storm on small topology.",
        base_scenario="nasim_tiny_5",
        benign_burst_prob=0.40,
        sensor_dropout_prob=0.25,
        false_positive_noise=0.18,
    ),
)


def make_stressed_env(profile: DefensiveStressProfile, *, seed: int = 42) -> NASimDefensiveEnv:
    """Instantiate an isolated synthetic NASim env overridden with the requested defensive stressor."""
    from dataclasses import replace

    env = NASimDefensiveEnv(profile.base_scenario, seed=seed)
    env.config = replace(
        env.config,
        name=profile.name,
        benign_burst_prob=profile.benign_burst_prob,
        sensor_dropout_prob=profile.sensor_dropout_prob,
        false_positive_noise=profile.false_positive_noise,
    )
    return env
