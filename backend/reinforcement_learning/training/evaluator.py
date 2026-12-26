"""Phase 9 (R3): Multi-seed RL policy benchmark across seen & unseen topologies."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from backend.reinforcement_learning.agents.deep_rl import (
    ConstrainedSafePPOAgent,
    DQNDefenseAgent,
    PPODefenseAgent,
)
from backend.reinforcement_learning.policies.baselines import (
    ContextualBanditPolicy,
    NoDefensePolicy,
    RuleBasedDefensePolicy,
)
from backend.simulation.environment.gym_env import CyberDefenseEnv, RewardWeights
from backend.simulation.network_twin.twin import AttackScenario


class DefensePolicyProtocol(Protocol):
    name: str

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray) -> int: ...


def evaluate_policy(
    policy: DefensePolicyProtocol,
    *,
    topology_name: str = "enterprise_standard",
    seeds: list[int] | None = None,
    reward_weights: RewardWeights | None = None,
) -> dict[str, Any]:
    """Evaluate a defense policy across all 4 scenarios and multiple seeds."""
    eval_seeds = seeds or [42, 137, 256]
    scenarios = list(AttackScenario)
    ep_rewards: list[float] = []
    ep_damage: list[float] = []
    ep_disruption: list[float] = []
    ep_fp: list[int] = []
    ep_contained: list[int] = []
    total_policy_violations = 0

    for s in eval_seeds:
        for sc in scenarios:
            env = CyberDefenseEnv(
                topology_name=topology_name,
                scenario=sc,
                reward_weights=reward_weights,
                apply_policy_shield=True,
                seed=s,
            )
            obs, _ = env.reset(seed=s, scenario=sc)
            done = False
            cum_r = 0.0
            while not done:
                act = policy.select_action(obs, env.action_mask())
                obs, r, term, trunc, _ = env.step(act)
                cum_r += r
                done = term or trunc
            ep_rewards.append(cum_r)
            ep_damage.append(env.total_damage)
            ep_disruption.append(env.total_disruption)
            ep_fp.append(env.total_false_containments)
            ep_contained.append(1 if env.twin.is_threat_contained() else 0)
            total_policy_violations += env.policy_violations

    return {
        "policy": policy.name,
        "topology": topology_name,
        "episodes": len(ep_rewards),
        "mean_reward": round(float(np.mean(ep_rewards)), 4),
        "std_reward": round(float(np.std(ep_rewards)), 4),
        "mean_damage": round(float(np.mean(ep_damage)), 4),
        "mean_disruption": round(float(np.mean(ep_disruption)), 4),
        "mean_false_containments": round(float(np.mean(ep_fp)), 4),
        "containment_rate": round(float(np.mean(ep_contained)), 4),
        "policy_violations": total_policy_violations,
    }


def run_rl_comparison_benchmark(
    *,
    train_episodes: int = 45,
    eval_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Compare No-Defense, Rule-Based, Contextual Bandit, DQN, PPO, and Constrained Safe PPO."""
    train_env = CyberDefenseEnv(topology_name="enterprise_standard", apply_policy_shield=True, seed=42)

    policies: list[DefensePolicyProtocol] = [
        NoDefensePolicy(),
        RuleBasedDefensePolicy(),
        ContextualBanditPolicy().train(train_env, episodes=train_episodes, seed=42),
        DQNDefenseAgent(seed=42).train(train_env, episodes=train_episodes, seed=42),
        PPODefenseAgent(seed=42).train(train_env, episodes=train_episodes, seed=42),
        ConstrainedSafePPOAgent(seed=42).train(train_env, episodes=train_episodes, seed=42),
    ]

    seen_results = [evaluate_policy(p, topology_name="enterprise_standard", seeds=eval_seeds) for p in policies]
    unseen_results = [evaluate_policy(p, topology_name="enterprise_unseen", seeds=eval_seeds) for p in policies]
    eval_seeds_used = eval_seeds or [42, 137, 256]
    return {
        "benchmark_id": "phase9_rl",
        "is_synthetic": True,
        "environment_type": "deterministic_discrete_event_simulator_level1",
        "environment_version": "1.0.0",
        "topologies": ["enterprise_standard", "enterprise_unseen"],
        "scenarios": [sc.value for sc in AttackScenario],
        "episode_count_per_policy_per_topology": len(eval_seeds_used) * len(list(AttackScenario)),
        "training_seeds": [42],
        "evaluation_seeds": eval_seeds_used,
        "policy_versions": {p.name: "1.0.0" for p in policies},
        "limitations": [
            "SYNTHETIC LEVEL-1 SIMULATOR: 7-asset seen and 9-asset unseen handcrafted graphs.",
            "Demonstrates control-loop and Policy Shield mechanics only; NOT enterprise cyber-range validation.",
            "Superseded for statistical multi-seed evaluation by phase17_safe_rl_v2_benchmark.json.",
        ],
        "seen_topology": seen_results,
        "unseen_topology": unseen_results,
    }
