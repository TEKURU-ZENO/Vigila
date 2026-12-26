"""Phase 23 Experiment Runner: Independent CAGE Cyber Range + Improved Recurrent Safe PPO (GRU-GAE) Benchmark."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backend.reinforcement_learning.agents.deep_rl import ConstrainedSafePPOAgent, DQNDefenseAgent, PPODefenseAgent
from backend.reinforcement_learning.policies.baselines import NoDefensePolicy, RuleBasedDefensePolicy
from backend.reinforcement_learning.safe_rl_v2.benchmark import RandomShieldedPolicy, _dist_stats, _train_on_stochastic_twin
from backend.reinforcement_learning.safe_rl_v2.recurrent_ppo import RecurrentSafePPOAgent
from backend.simulation.independent_range.range_env import (
    IndependentCyberRangeEnv,
    RangeAction,
    RangeScenario,
)
from backend.simulation.independent_range.shield_audit import run_shield_independence_audit
from backend.simulation.stochastic_twin.env_v2 import StochasticCyberTwinEnv, StochasticScenario


class RangeRuleBasedPolicy:
    """Strong deterministic SOC playbook baseline for IndependentCyberRangeEnv."""

    name = "rule_based_range"

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray) -> int:
        red_sig, conf, tel_ok, unc, crit = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3]), float(obs[4])
        rooted = float(obs[7])
        if tel_ok < 0.5 or unc > 0.55:
            return int(RangeAction.ANALYZE_TELEMETRY)
        if red_sig < 0.35 or conf < 0.45:
            return int(RangeAction.ANALYZE_TELEMETRY)
        if rooted > 0.0 or (red_sig >= 0.72 and conf >= 0.72):
            return int(RangeAction.RESTORE_SERVICE)
        if crit >= 0.75 and action_mask[RangeAction.ISOLATE_HOST] < 0.5:
            return int(RangeAction.ESCALATE_COMMANDER)
        return int(RangeAction.DEPLOY_DECOY)


def _eval_on_range(
    policy: Any,
    *,
    topologies: tuple[str, ...],
    eval_seeds: tuple[int, ...],
) -> dict[str, list[float]]:
    bucket: dict[str, list[float]] = {
        k: [] for k in ("reward", "damage", "disruption", "false_containments", "availability", "contained", "violations")
    }
    scenarios = list(RangeScenario)
    for topo in topologies:
        for s in eval_seeds:
            for sc in scenarios:
                env = IndependentCyberRangeEnv(topology_name=topo, scenario=sc, seed=s)
                obs, _ = env.reset(seed=s, scenario=sc)
                if hasattr(policy, "reset_memory"):
                    policy.reset_memory()
                done = False
                cum_r = 0.0
                while not done:
                    act = policy.select_action(obs, env.action_mask(obs))
                    obs, r, term, trunc, _ = env.step(act)
                    cum_r += r
                    done = term or trunc
                bucket["reward"].append(cum_r)
                bucket["damage"].append(env.total_damage)
                bucket["disruption"].append(env.total_disruption)
                bucket["false_containments"].append(float(env.total_false_containments))
                bucket["availability"].append(env.mean_service_availability * 100.0)
                bucket["contained"].append(1.0 if env.is_contained() else 0.0)
                bucket["violations"].append(float(env.policy_violations))
    return bucket


def _summarize_bucket(name: str, b: dict[str, list[float]]) -> dict[str, Any]:
    return {
        "policy": name,
        "episodes_evaluated": len(b["reward"]),
        "reward": _dist_stats(b["reward"]),
        "damage": _dist_stats(b["damage"]),
        "disruption": _dist_stats(b["disruption"]),
        "false_containments": _dist_stats(b["false_containments"]),
        "service_availability_pct": _dist_stats(b["availability"]),
        "containment_rate": round(float(np.mean(b["contained"])), 4),
        "total_policy_violations": int(sum(b["violations"])),
    }


def run_phase23_benchmark(
    *,
    train_seeds: tuple[int, ...] = (11, 29, 47),
    eval_seeds: tuple[int, ...] = (101, 202, 303, 404, 505),
) -> dict[str, Any]:
    """Benchmark RecurrentSafePPO (GRU-GAE) vs RuleBased & Baselines on BOTH Level 2 Twin & Independent Range."""
    torch.set_num_threads(2)
    shield_audit = run_shield_independence_audit()

    # --- Track 1: Independent CAGE-inspired Cyber Range (Unseen Bank-16 & Hospital-15 Topologies) ---
    unseen_range_topos = ("cage_unseen_bank_16", "cage_unseen_hospital_15")
    range_scenarios = list(RangeScenario)
    range_policy_names = [
        "no_defense",
        "random_shielded",
        "rule_based_range",
        "dqn_range",
        "ppo_range",
        "recurrent_safe_ppo_gru",
    ]
    range_agg: dict[str, dict[str, list[float]]] = {
        p: {
            k: []
            for k in ("reward", "damage", "disruption", "false_containments", "availability", "contained", "violations")
        }
        for p in range_policy_names
    }

    for tr_seed in train_seeds:

        def _range_factory(ep_seed: int) -> IndependentCyberRangeEnv:
            return IndependentCyberRangeEnv(
                topology_name="cage_enterprise_12",
                scenario=range_scenarios[ep_seed % len(range_scenarios)],
                seed=ep_seed,
            )

        # Train DQN & PPO directly on IndependentCyberRangeEnv
        dqn_r = DQNDefenseAgent(obs_dim=IndependentCyberRangeEnv.OBSERVATION_DIM, seed=tr_seed)
        dqn_r.name = "dqn_range"
        rng_d = np.random.default_rng(tr_seed)
        for ep in range(120):
            env = _range_factory(tr_seed + ep)
            obs, _ = env.reset(seed=tr_seed + ep)
            done = False
            eps = max(0.06, 0.45 * (1.0 - ep / 120.0))
            while not done:
                m = env.action_mask(obs)
                a = dqn_r.select_action(obs, m, epsilon=eps)
                nobs, r, term, trunc, _ = env.step(a)
                done = term or trunc
                dqn_r.replay.append((obs, a, r, nobs, done))
                obs = nobs
                if len(dqn_r.replay) >= 32:
                    idxs = rng_d.choice(len(dqn_r.replay), size=32, replace=False)
                    batch = [dqn_r.replay[int(i)] for i in idxs]
                    s = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32)
                    ab = torch.tensor([b[1] for b in batch], dtype=torch.long).unsqueeze(1)
                    rb = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                    ns = torch.tensor(np.array([b[3] for b in batch]), dtype=torch.float32)
                    db = torch.tensor([float(b[4]) for b in batch], dtype=torch.float32)
                    qp = dqn_r.q_net(s).gather(1, ab).squeeze(1)
                    with torch.no_grad():
                        tgt = rb + 0.95 * (1.0 - db) * dqn_r.target_net(ns).max(dim=1).values
                    loss = torch.nn.functional.smooth_l1_loss(qp, tgt)
                    dqn_r.opt.zero_grad()
                    loss.backward()
                    dqn_r.opt.step()
            if (ep + 1) % 10 == 0:
                dqn_r.target_net.load_state_dict(dqn_r.q_net.state_dict())

        ppo_r = PPODefenseAgent(obs_dim=IndependentCyberRangeEnv.OBSERVATION_DIM, seed=tr_seed)
        ppo_r.name = "ppo_range"
        for ep in range(120):
            env = _range_factory(tr_seed + ep)
            obs, _ = env.reset(seed=tr_seed + ep)
            st, mk, ac_l, lp_l, rw_l, vl_l = [], [], [], [], [], []
            done = False
            while not done:
                m = env.action_mask(obs)
                with torch.no_grad():
                    ot = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
                    mt = torch.from_numpy(m.astype(np.float32)).unsqueeze(0)
                    lg, v = ppo_r.ac(ot)
                    dist = torch.distributions.Categorical(logits=lg.masked_fill(mt < 0.5, -1e9))
                    at = dist.sample()
                    lp = float(dist.log_prob(at).item())
                a = int(at.item())
                nobs, r, term, trunc, _ = env.step(a)
                st.append(obs)
                mk.append(m)
                ac_l.append(a)
                lp_l.append(lp)
                rw_l.append(r)
                vl_l.append(float(v.item()))
                obs = nobs
                done = term or trunc
            rets = np.zeros(len(rw_l), dtype=np.float32)
            run = 0.0
            for i in reversed(range(len(rw_l))):
                run = rw_l[i] + 0.95 * run
                rets[i] = run
            ppo_r._update_ppo(st, mk, ac_l, lp_l, rets, rets - np.array(vl_l, dtype=np.float32))

        # Improved RecurrentSafePPO (GRU-GAE + Safe Warm-Start + Lagrangian Bounds)
        rec_r = RecurrentSafePPOAgent(obs_dim=IndependentCyberRangeEnv.OBSERVATION_DIM, seed=tr_seed)
        rec_r.warm_start_from_safe_prior(_range_factory, RangeRuleBasedPolicy(), episodes=32, epochs=8, seed=tr_seed)
        rec_r.train_on_env_factory(_range_factory, episodes=168, batch_episodes=12, seed=tr_seed)

        for pol in (NoDefensePolicy(), RandomShieldedPolicy(seed=tr_seed), RangeRuleBasedPolicy(), dqn_r, ppo_r, rec_r):
            res = _eval_on_range(pol, topologies=unseen_range_topos, eval_seeds=eval_seeds)
            for k, vals in res.items():
                range_agg[pol.name][k].extend(vals)

    # --- Track 2: Upgraded RecurrentSafePPO vs RuleBased & ConstrainedSafePPO on Level 2 Stochastic Twin (Unseen) ---
    unseen_twin_topos = ("unseen_finance_16", "unseen_ot_campus_15")
    seen_twin_topos = ("enterprise_hq_12", "hybrid_cloud_14")
    twin_scenarios = list(StochasticScenario)
    twin_policy_names = ["rule_based", "dqn", "constrained_safe_ppo", "recurrent_safe_ppo_gru"]
    twin_agg: dict[str, dict[str, list[float]]] = {
        p: {
            k: []
            for k in ("reward", "damage", "disruption", "false_containments", "availability", "contained", "violations")
        }
        for p in twin_policy_names
    }

    for tr_seed in train_seeds:

        def _twin_factory(ep_seed: int) -> StochasticCyberTwinEnv:
            return StochasticCyberTwinEnv(
                topology_name=seen_twin_topos[ep_seed % len(seen_twin_topos)],
                scenario=twin_scenarios[ep_seed % len(twin_scenarios)],
                use_safety_shield=True,
                seed=ep_seed,
            )

        rec_twin = RecurrentSafePPOAgent(obs_dim=StochasticCyberTwinEnv.OBSERVATION_DIM, seed=tr_seed)
        rec_twin.warm_start_from_safe_prior(_twin_factory, RuleBasedDefensePolicy(), episodes=36, epochs=8, seed=tr_seed)
        rec_twin.train_on_env_factory(_twin_factory, episodes=180, batch_episodes=12, seed=tr_seed)

        pols_twin: list[Any] = [
            RuleBasedDefensePolicy(),
            _train_on_stochastic_twin(
                DQNDefenseAgent(seed=tr_seed), train_topologies=seen_twin_topos, episodes=96, seed=tr_seed
            ),
            _train_on_stochastic_twin(
                ConstrainedSafePPOAgent(disruption_budget=1.2, fp_budget=0.10, seed=tr_seed),
                train_topologies=seen_twin_topos,
                episodes=96,
                seed=tr_seed,
            ),
            rec_twin,
        ]
        for pol in pols_twin:
            b = twin_agg[pol.name]
            for topo in unseen_twin_topos:
                for ev_s in eval_seeds:
                    for sc in twin_scenarios:
                        env = StochasticCyberTwinEnv(topology_name=topo, scenario=sc, use_safety_shield=True, seed=ev_s)
                        obs, _ = env.reset(seed=ev_s, scenario=sc)
                        if hasattr(pol, "reset_memory"):
                            pol.reset_memory()
                        done = False
                        cum_r = 0.0
                        while not done:
                            a = pol.select_action(obs, env.action_mask())
                            obs, r, term, trunc, _ = env.step(a)
                            cum_r += r
                            done = term or trunc
                        b["reward"].append(cum_r)
                        b["damage"].append(env.total_damage)
                        b["disruption"].append(env.total_disruption)
                        b["false_containments"].append(float(env.total_false_containments))
                        b["availability"].append(env.mean_service_availability * 100.0)
                        b["contained"].append(1.0 if env.is_threat_contained() else 0.0)
                        b["violations"].append(float(env.policy_violations))

    return {
        "benchmark_id": "phase23_independent_range_and_recurrent_safe_rl",
        "is_synthetic": True,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "environment_type": "independent_cage_cyber_range_and_level2_stochastic_twin",
        "environment_version": IndependentCyberRangeEnv.ENVIRONMENT_VERSION,
        "training_seeds": list(train_seeds),
        "evaluation_seeds": list(eval_seeds),
        "shield_independence_audit": shield_audit,
        "limitations": [
            "SYNTHETIC SIMULATION ARTIFACT: Both the CAGE-inspired Cyber Range and Level 2 Twin are isolated simulators, "
            "NOT live production networks.",
            "Zero policy violations are strictly bounded by the tested simulators and FrozenSafetyShield checks.",
            "RL agents remain advisory/policy-bounded; production actuation requires Phase 24 maturity sign-off.",
        ],
        "independent_cage_range_unseen": [_summarize_bucket(p, range_agg[p]) for p in range_policy_names],
        "level2_stochastic_twin_unseen_upgrade": [_summarize_bucket(p, twin_agg[p]) for p in twin_policy_names],
    }


if __name__ == "__main__":
    rep = run_phase23_benchmark()
    out = Path("research/reports/phase23_independent_range_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved Phase 23 Independent Range & Recurrent Safe PPO benchmark to {out}")
