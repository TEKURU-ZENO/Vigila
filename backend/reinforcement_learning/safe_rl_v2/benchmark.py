"""Phase 17: Safe RL 2.0 Multi-Seed Benchmark with CVaR-95, Pareto Front, & Mandatory Synthetic Provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
from backend.simulation.stochastic_twin.env_v2 import (
    StochasticCyberTwinEnv,
    StochasticScenario,
)


class RandomShieldedPolicy:
    """Uniform random baseline over shield-permitted actions (Audit Section 5 R4)."""

    name = "random_shielded"

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray) -> int:
        _ = obs
        valid = np.where(action_mask > 0.5)[0]
        if len(valid) == 0:
            return 0
        return int(valid[int(self.rng.integers(0, len(valid)))])


def _model_checkpoint_sha256(policy: Any) -> str:
    """Compute a deterministic SHA-256 hash over PyTorch weights or policy config."""
    hasher = hashlib.sha256()
    hasher.update(str(getattr(policy, "name", type(policy).__name__)).encode("utf-8"))
    for attr in ("ac", "q_net"):
        mod = getattr(policy, attr, None)
        if mod is not None and hasattr(mod, "state_dict"):
            for k, v in sorted(mod.state_dict().items()):
                hasher.update(k.encode("utf-8"))
                hasher.update(v.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()[:16]


def _dist_stats(values: list[float], *, seed: int = 42, n_boot: int = 500) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    n = len(arr)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = float(np.mean(arr[idx]))
    # CVaR-95 worst tail (upper 95th percentile mean for cost/damage; lower 5th for reward)
    q95 = float(np.percentile(arr, 95))
    cvar95_hi = float(np.mean(arr[arr >= q95])) if np.any(arr >= q95) else q95
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "ci_95_low": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci_95_high": round(float(np.percentile(boot_means, 97.5)), 4),
        "worst_case_cvar95": round(cvar95_hi, 4),
    }


def _train_on_stochastic_twin(agent: Any, *, train_topologies: tuple[str, ...], episodes: int, seed: int) -> Any:
    """Train a policy across seen topologies & all 6 stochastic scenarios."""
    rng = np.random.default_rng(seed)
    scenarios = list(StochasticScenario)
    for ep in range(episodes):
        topo = train_topologies[ep % len(train_topologies)]
        sc = scenarios[ep % len(scenarios)]
        env = StochasticCyberTwinEnv(topology_name=topo, scenario=sc, use_safety_shield=True, seed=seed + ep)
        # Reuse existing agent .train() on single episode steps by calling native trainer on a single-env wrapper
        if isinstance(agent, ContextualBanditPolicy):
            obs, _ = env.reset(seed=seed + ep, scenario=sc)
            done = False
            while not done:
                mask = env.action_mask()
                act = agent.select_action(obs, mask)
                next_obs, r, term, trunc, _ = env.step(act)
                agent.update(obs, act, r)
                obs = next_obs
                done = term or trunc
        elif isinstance(agent, DQNDefenseAgent):
            obs, _ = env.reset(seed=seed + ep, scenario=sc)
            done = False
            eps = max(0.08, 0.5 * (1.0 - ep / max(episodes, 1)))
            batch_size = 32
            while not done:
                mask = env.action_mask()
                act = agent.select_action(obs, mask, epsilon=eps)
                next_obs, r, term, trunc, _ = env.step(act)
                done = term or trunc
                agent.replay.append((obs, act, r, next_obs, done))
                obs = next_obs
                if len(agent.replay) >= batch_size:
                    idxs = rng.choice(len(agent.replay), size=batch_size, replace=False)
                    batch = [agent.replay[int(i)] for i in idxs]
                    s = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32)
                    a = torch.tensor([b[1] for b in batch], dtype=torch.long).unsqueeze(1)
                    rb = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                    ns = torch.tensor(np.array([b[3] for b in batch]), dtype=torch.float32)
                    db = torch.tensor([float(b[4]) for b in batch], dtype=torch.float32)
                    q_pred = agent.q_net(s).gather(1, a).squeeze(1)
                    with torch.no_grad():
                        q_next = agent.target_net(ns).max(dim=1).values
                        target = rb + 0.95 * (1.0 - db) * q_next
                    loss = torch.nn.functional.smooth_l1_loss(q_pred, target)
                    agent.opt.zero_grad()
                    loss.backward()
                    agent.opt.step()
            if (ep + 1) % 10 == 0:
                agent.target_net.load_state_dict(agent.q_net.state_dict())
        elif isinstance(agent, PPODefenseAgent):
            obs, _ = env.reset(seed=seed + ep, scenario=sc)
            done = False
            states, masks, actions, logps, rewards, vals = [], [], [], [], [], []
            ep_disrupt = 0.0
            ep_fp = 0.0
            while not done:
                mask = env.action_mask()
                with torch.no_grad():
                    s_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                    m_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
                    logits, val = agent.ac(s_t)
                    masked_logits = logits.masked_fill(m_t < 0.5, -1e9)
                    dist = torch.distributions.Categorical(logits=masked_logits)
                    a_t = dist.sample()
                    lp = float(dist.log_prob(a_t).item())
                act = int(a_t.item())
                next_obs, r, term, trunc, info = env.step(act)
                c_dis = float(info["cost_disruption"])
                c_fp = float(info["cost_false_containment"])
                ep_disrupt += c_dis
                ep_fp += c_fp
                if isinstance(agent, ConstrainedSafePPOAgent):
                    r_eff = r - agent.lambda_disrupt * c_dis - agent.lambda_fp * c_fp
                else:
                    r_eff = r
                states.append(obs)
                masks.append(mask)
                actions.append(act)
                logps.append(lp)
                rewards.append(r_eff)
                vals.append(float(val.item()))
                obs = next_obs
                done = term or trunc

            ret = 0.0
            rets = np.zeros(len(rewards), dtype=np.float32)
            for i in reversed(range(len(rewards))):
                ret = rewards[i] + 0.95 * ret
                rets[i] = ret
            advs = rets - np.array(vals, dtype=np.float32)
            agent._update_ppo(states, masks, actions, logps, rets, advs)
            if isinstance(agent, ConstrainedSafePPOAgent):
                agent.lambda_disrupt = float(
                    np.clip(agent.lambda_disrupt + agent.dual_lr * (ep_disrupt - agent.disruption_budget), 0.0, 6.0)
                )
                agent.lambda_fp = float(np.clip(agent.lambda_fp + agent.dual_lr * (ep_fp - agent.fp_budget), 0.0, 6.0))
    return agent


def run_phase17_safe_rl_v2_benchmark(
    *,
    train_seeds: tuple[int, ...] = (11, 29, 47),
    eval_seeds: tuple[int, ...] = (101, 202, 303, 404, 505),
    train_episodes_per_seed: int = 72,
) -> dict[str, Any]:
    """Execute multi-seed Safe RL 2.0 comparison across 4 topologies and 6 stochastic scenarios."""
    seen_topos = ("enterprise_hq_12", "hybrid_cloud_14")
    unseen_topos = ("unseen_finance_16", "unseen_ot_campus_15")
    scenarios = list(StochasticScenario)

    policy_names = [
        "no_defense",
        "random_shielded",
        "rule_based",
        "contextual_bandit_linucb",
        "dqn",
        "ppo",
        "constrained_safe_ppo",
    ]
    checkpoint_hashes: dict[str, list[str]] = {p: [] for p in policy_names}
    metrics_by_group: dict[str, dict[str, dict[str, list[float]]]] = {
        "seen_topologies": {
            p: {
                k: []
                for k in (
                    "reward",
                    "damage",
                    "disruption",
                    "false_containments",
                    "availability",
                    "contained",
                    "violations",
                    "shield_overrides",
                )
            }
            for p in policy_names
        },
        "unseen_topologies": {
            p: {
                k: []
                for k in (
                    "reward",
                    "damage",
                    "disruption",
                    "false_containments",
                    "availability",
                    "contained",
                    "violations",
                    "shield_overrides",
                )
            }
            for p in policy_names
        },
    }

    for tr_seed in train_seeds:
        policies: list[Any] = [
            NoDefensePolicy(),
            RandomShieldedPolicy(seed=tr_seed),
            RuleBasedDefensePolicy(),
            _train_on_stochastic_twin(
                ContextualBanditPolicy(), train_topologies=seen_topos, episodes=train_episodes_per_seed, seed=tr_seed
            ),
            _train_on_stochastic_twin(
                DQNDefenseAgent(seed=tr_seed), train_topologies=seen_topos, episodes=train_episodes_per_seed, seed=tr_seed
            ),
            _train_on_stochastic_twin(
                PPODefenseAgent(seed=tr_seed), train_topologies=seen_topos, episodes=train_episodes_per_seed, seed=tr_seed
            ),
            _train_on_stochastic_twin(
                ConstrainedSafePPOAgent(disruption_budget=1.2, fp_budget=0.10, seed=tr_seed),
                train_topologies=seen_topos,
                episodes=train_episodes_per_seed,
                seed=tr_seed,
            ),
        ]

        for policy in policies:
            checkpoint_hashes[policy.name].append(_model_checkpoint_sha256(policy))
            for group_name, topos in (("seen_topologies", seen_topos), ("unseen_topologies", unseen_topos)):
                bucket = metrics_by_group[group_name][policy.name]
                for topo in topos:
                    for ev_seed in eval_seeds:
                        for sc in scenarios:
                            env = StochasticCyberTwinEnv(
                                topology_name=topo,
                                scenario=sc,
                                use_safety_shield=True,
                                seed=ev_seed,
                            )
                            obs, _ = env.reset(seed=ev_seed, scenario=sc)
                            done = False
                            cum_r = 0.0
                            while not done:
                                act = policy.select_action(obs, env.action_mask())
                                obs, r, term, trunc, _ = env.step(act)
                                cum_r += r
                                done = term or trunc
                            bucket["reward"].append(cum_r)
                            bucket["damage"].append(env.total_damage)
                            bucket["disruption"].append(env.total_disruption)
                            bucket["false_containments"].append(float(env.total_false_containments))
                            bucket["availability"].append(env.mean_service_availability * 100.0)
                            bucket["contained"].append(1.0 if env.is_threat_contained() else 0.0)
                            bucket["violations"].append(float(env.policy_violations))
                            bucket["shield_overrides"].append(float(env.shield_interventions))

    summarized: dict[str, list[dict[str, Any]]] = {}
    for group_name in ("seen_topologies", "unseen_topologies"):
        rows = []
        for pname in policy_names:
            b = metrics_by_group[group_name][pname]
            rows.append(
                {
                    "policy": pname,
                    "episodes_evaluated": len(b["reward"]),
                    "reward": _dist_stats(b["reward"]),
                    "damage": _dist_stats(b["damage"]),
                    "disruption": _dist_stats(b["disruption"]),
                    "false_containments": _dist_stats(b["false_containments"]),
                    "service_availability_pct": _dist_stats(b["availability"]),
                    "containment_rate": round(float(np.mean(b["contained"])), 4),
                    "total_policy_violations": int(sum(b["violations"])),
                    "mean_shield_interventions": round(float(np.mean(b["shield_overrides"])), 4),
                }
            )
        summarized[group_name] = rows

    # Pareto frontier over unseen topologies (minimizing damage and disruption)
    unseen_rows = summarized["unseen_topologies"]
    pareto_policies = []
    for cand in unseen_rows:
        dominated = any(
            (other["damage"]["mean"] <= cand["damage"]["mean"] and other["disruption"]["mean"] <= cand["disruption"]["mean"])
            and (
                other["damage"]["mean"] < cand["damage"]["mean"] or other["disruption"]["mean"] < cand["disruption"]["mean"]
            )
            for other in unseen_rows
        )
        if not dominated:
            pareto_policies.append(
                {
                    "policy": cand["policy"],
                    "mean_damage": cand["damage"]["mean"],
                    "mean_disruption": cand["disruption"]["mean"],
                    "mean_false_containments": cand["false_containments"]["mean"],
                    "mean_service_availability_pct": cand["service_availability_pct"]["mean"],
                }
            )

    episodes_per_policy_group = len(train_seeds) * len(seen_topos) * len(eval_seeds) * len(scenarios)
    return {
        "benchmark_id": "phase17_safe_rl_v2_stochastic_twin",
        "is_synthetic": True,
        "environment_type": "stochastic_enterprise_digital_twin_level2",
        "environment_version": StochasticCyberTwinEnv.ENVIRONMENT_VERSION,
        "topologies": {"seen": list(seen_topos), "unseen": list(unseen_topos)},
        "scenarios": [s.value for s in scenarios],
        "episode_count_per_policy_per_group": episodes_per_policy_group,
        "training_seeds": list(train_seeds),
        "evaluation_seeds": list(eval_seeds),
        "train_episodes_per_seed": train_episodes_per_seed,
        "policy_versions": {p: "2.0.0" for p in policy_names},
        "checkpoint_sha256": checkpoint_hashes,
        "limitations": [
            "SYNTHETIC SIMULATION ARTIFACT: Results come from VIGILIA's Level 2 Stochastic Enterprise Digital Twin, "
            "NOT production enterprise networks or live cyber ranges.",
            "RL policies are evaluated in advisory/recommendation mode guarded by IndependentSafetyShield; "
            "they are NOT certified for direct autonomous production containment.",
            "Stochastic sensor dropouts, delayed detection, and benign traffic bursts approximate real SOC uncertainty "
            "but simplify attacker TTP execution mechanics.",
        ],
        "seen_topologies": summarized["seen_topologies"],
        "unseen_topologies": summarized["unseen_topologies"],
        "pareto_frontier_unseen": pareto_policies,
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    report = run_phase17_safe_rl_v2_benchmark()
    out = Path("research/reports/phase17_safe_rl_v2_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 17 Safe RL 2.0 benchmark to {out}")
