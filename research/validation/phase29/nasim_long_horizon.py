"""Phase 29 Follow-Up: Longer-Horizon Multi-Seed RecurrentSafePPO Evaluation on External NASim-Spec Range.

Addresses the Phase 29 finding where a 72-episode training budget caused RecurrentSafePPO (GRU-GAE)
to underfit (-27 to -37 reward) on NASim topologies. Re-evaluates across 3 training seeds x 240 episodes
with behavioral-cloning warm-start, GAE(lambda), reward scaling, and paired Holm-Bonferroni tests vs RuleBased.
Preserves `operational_and_range_report.json` untouched as historical baseline!
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backend.reinforcement_learning.safe_rl_v2.recurrent_ppo import RecurrentSafePPOAgent
from backend.simulation.external_range.nasim_spec import NASimDefensiveEnv, list_nasim_scenarios
from research.evaluation.bootstrap.resampling import apply_holm_bonferroni
from research.validation.phase29.operational_and_range_validation import (
    _NASimRuleBasedPolicy,
    _paired_episode_bootstrap_test,
    _SimpleShieldedDQN,
    _SimpleStatelessPPO,
)


def _balanced_bc_warm_start(
    agent: RecurrentSafePPOAgent,
    env_factory: Any,
    prior_policy: Any,
    *,
    episodes: int = 40,
    epochs: int = 24,
    seed: int = 42,
) -> dict[int, int]:
    """Class-balanced behavioral-cloning warm-start preventing majority-class NOOP collapse on NASim."""
    import torch.nn as nn

    ep_obs: list[np.ndarray] = []
    ep_acts: list[np.ndarray] = []
    ep_masks: list[np.ndarray] = []
    counts = np.zeros(NASimDefensiveEnv.ACTION_DIM, dtype=np.float64)

    for ep in range(episodes):
        env = env_factory(seed + ep)
        obs, _ = env.reset(seed=seed + ep)
        eo, ea, em = [], [], []
        done = False
        while not done:
            mask = env.action_mask(shield_enabled=True)
            act = int(prior_policy.select_action(obs, mask))
            eo.append(np.nan_to_num(obs.astype(np.float32)))
            ea.append(act)
            em.append(mask.astype(np.float32))
            counts[act] += 1.0
            obs, _, t, tr, _ = env.step(act)
            done = t or tr
        ep_obs.append(np.array(eo, dtype=np.float32))
        ep_acts.append(np.array(ea, dtype=np.int64))
        ep_masks.append(np.array(em, dtype=np.float32))

    # Inverse-sqrt class weighting so rare ISOLATE/ESCALATE/RATE_LIMIT actions are faithfully learned
    weights = np.where(counts > 0, np.sqrt(np.max(counts) / np.maximum(counts, 1.0)), 1.0)
    weights = np.clip(weights, 1.0, 6.0).astype(np.float32)
    ce = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    agent.ac.train()
    for _ in range(epochs):
        agent.opt.zero_grad()
        loss = torch.tensor(0.0)
        for o_a, a_a, m_a in zip(ep_obs, ep_acts, ep_masks, strict=True):
            logits, _ = agent.ac.forward_sequence(torch.from_numpy(o_a).unsqueeze(0))
            masked = logits.masked_fill(torch.from_numpy(m_a) < 0.5, -1e9)
            loss = loss + ce(masked, torch.from_numpy(a_a))
        (loss / max(len(ep_obs), 1)).backward()
        nn.utils.clip_grad_norm_(agent.ac.parameters(), 1.0)
        agent.opt.step()
    agent.ac.eval()
    return {i: int(counts[i]) for i in range(len(counts))}


def run_nasim_long_horizon_benchmark(
    *,
    train_seeds: tuple[int, ...] = (42, 101, 202),
    episodes_per_seed: int = 120,
    bc_warm_start_episodes: int = 40,
    eval_episodes_per_scenario: int = 40,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    scenarios = list_nasim_scenarios()
    rule_pol = _NASimRuleBasedPolicy()

    def train_factory(s: int) -> NASimDefensiveEnv:
        return NASimDefensiveEnv("nasim_small_honeypot_10", seed=s)

    # Train 3 independent seeds of RecurrentSafePPO with class-balanced BC warm-start + calibrated dual budgets
    rec_agents: list[RecurrentSafePPOAgent] = []
    bc_action_counts: dict[int, int] = {}
    for ts in train_seeds:
        agent = RecurrentSafePPOAgent(
            obs_dim=NASimDefensiveEnv.OBSERVATION_DIM,
            num_actions=NASimDefensiveEnv.ACTION_DIM,
            hidden_dim=48,
            disruption_budget=3.5,
            fp_budget=0.40,
            lr=2.5e-3,
            seed=ts,
        )
        agent.lambda_disrupt = 0.05
        agent.lambda_fp = 0.30
        agent.dual_lr = 0.03
        bc_action_counts = _balanced_bc_warm_start(
            agent, train_factory, rule_pol, episodes=bc_warm_start_episodes, epochs=24, seed=ts
        )
        agent.train_on_env_factory(train_factory, episodes=episodes_per_seed, batch_episodes=15, seed=ts + 1000)
        rec_agents.append(agent)

    stateless_ppo = _SimpleStatelessPPO(NASimDefensiveEnv.OBSERVATION_DIM, NASimDefensiveEnv.ACTION_DIM, seed=42).train(
        train_factory, episodes=episodes_per_seed, seed=42
    )
    dqn = _SimpleShieldedDQN(NASimDefensiveEnv.OBSERVATION_DIM, NASimDefensiveEnv.ACTION_DIM, seed=42).train(
        train_factory, episodes=episodes_per_seed, seed=42
    )

    scenario_results: dict[str, Any] = {}
    paired_raw = []
    total_violations = 0

    for sc_idx, sc_name in enumerate(scenarios):
        eval_seeds = [20_000 + sc_idx * 1_000 + i for i in range(eval_episodes_per_scenario)]
        pol_rewards: dict[str, np.ndarray] = {}
        pol_summaries: dict[str, dict[str, Any]] = {}

        def _eval_single(
            pol: Any, label: str, *, _seeds: list[int] = eval_seeds, _sc: str = sc_name
        ) -> tuple[np.ndarray, dict[str, Any]]:
            ep_rews, ep_dmg, ep_fp, ep_avail, ep_viol, ep_cont = [], [], [], [], [], []
            for es in _seeds:
                env = NASimDefensiveEnv(_sc, seed=es)
                obs, _ = env.reset(seed=es)
                pol.reset_memory()
                done = False
                tot_r = 0.0
                last_info: dict[str, Any] = {}
                while not done:
                    mask = env.action_mask(shield_enabled=True)
                    act = int(pol.select_action(obs, mask, deterministic=True))
                    obs, r, t, tr, last_info = env.step(act)
                    tot_r += float(r)
                    done = t or tr
                ep_rews.append(tot_r)
                ep_dmg.append(float(last_info.get("damage_total", 0.0)))
                ep_fp.append(float(last_info.get("false_containments", 0)))
                ep_avail.append(float(last_info.get("mean_availability", 1.0)))
                ep_viol.append(int(last_info.get("policy_violations", 0)))
                ep_cont.append(1.0 if last_info.get("contained") else 0.0)
            arr = np.asarray(ep_rews, dtype=np.float64)
            k_tail = max(1, int(0.10 * len(arr)))
            summ = {
                "mean_reward": round(float(np.mean(arr)), 4),
                "std_reward": round(float(np.std(arr)), 4),
                "cvar_10_reward": round(float(np.mean(np.sort(arr)[:k_tail])), 4),
                "mean_damage": round(float(np.mean(ep_dmg)), 4),
                "mean_false_containments": round(float(np.mean(ep_fp)), 4),
                "mean_availability": round(float(np.mean(ep_avail)), 5),
                "containment_rate": round(float(np.mean(ep_cont)), 4),
                "total_hard_policy_violations": int(sum(ep_viol)),
            }
            return arr, summ

        for pol, name in (
            (rule_pol, "rule_based_deterministic"),
            (dqn, "shielded_dqn_long"),
            (stateless_ppo, "stateless_safe_ppo_long"),
        ):
            r_arr, summ = _eval_single(pol, name)
            pol_rewards[name] = r_arr
            pol_summaries[name] = summ
            total_violations += summ["total_hard_policy_violations"]

        # Aggregate 3 training seeds of RecurrentSafePPO on identical evaluation seeds
        seed_rewards = []
        seed_dmg, seed_fp, seed_avail, seed_cont, seed_viol = [], [], [], [], 0
        for ag in rec_agents:
            ra, sm = _eval_single(ag, "recurrent_safe_ppo_gru_long")
            seed_rewards.append(ra)
            seed_dmg.append(sm["mean_damage"])
            seed_fp.append(sm["mean_false_containments"])
            seed_avail.append(sm["mean_availability"])
            seed_cont.append(sm["containment_rate"])
            seed_viol += sm["total_hard_policy_violations"]
        mean_rec_arr = np.mean(np.vstack(seed_rewards), axis=0)
        k_tail = max(1, int(0.10 * len(mean_rec_arr)))
        pol_rewards["recurrent_safe_ppo_gru_long"] = mean_rec_arr
        pol_summaries["recurrent_safe_ppo_gru_long"] = {
            "n_train_seeds": len(train_seeds),
            "mean_reward": round(float(np.mean(mean_rec_arr)), 4),
            "std_reward": round(float(np.std(mean_rec_arr)), 4),
            "cvar_10_reward": round(float(np.mean(np.sort(mean_rec_arr)[:k_tail])), 4),
            "mean_damage": round(float(np.mean(seed_dmg)), 4),
            "mean_false_containments": round(float(np.mean(seed_fp)), 4),
            "mean_availability": round(float(np.mean(seed_avail)), 5),
            "containment_rate": round(float(np.mean(seed_cont)), 4),
            "total_hard_policy_violations": int(seed_viol),
        }
        total_violations += seed_viol

        for rl_name in ("shielded_dqn_long", "stateless_safe_ppo_long", "recurrent_safe_ppo_gru_long"):
            paired_raw.append(
                _paired_episode_bootstrap_test(
                    pol_rewards[rl_name],
                    pol_rewards["rule_based_deterministic"],
                    model_a=f"{rl_name}@{sc_name}",
                    model_b=f"rule_based_deterministic@{sc_name}",
                    metric_name="mean_reward",
                    n_resamples=n_bootstrap,
                    seed=42,
                )
            )
        scenario_results[sc_name] = {
            "is_synthetic": True,
            "n_eval_episodes": eval_episodes_per_scenario,
            "policies": pol_summaries,
        }

    corrected = apply_holm_bonferroni(paired_raw, alpha=0.05)
    return {
        "benchmark_id": "phase29_nasim_long_horizon_multiseed",
        "is_synthetic": True,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "train_seeds": list(train_seeds),
        "episodes_per_seed": episodes_per_seed,
        "bc_warm_start_episodes": bc_warm_start_episodes,
        "bc_warm_start_balanced_action_counts": bc_action_counts,
        "shield_hard_invariant_violations_total": total_violations,
        "scenarios": scenario_results,
        "paired_vs_rule_based_holm_bonferroni": [t.to_dict() for t in corrected],
        "advisory_governance_verdict": (
            "RL agents remain strictly ADVISORY behind deterministic playbooks and FrozenSafetyShield."
        ),
    }


if __name__ == "__main__":
    rep = run_nasim_long_horizon_benchmark()
    out_path = Path("research/reports/phase29/nasim_long_horizon_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved NASim long-horizon report -> {out_path} ({rep['runtime_seconds']}s)")
