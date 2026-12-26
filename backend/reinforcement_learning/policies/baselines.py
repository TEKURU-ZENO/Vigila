"""Baseline policies: No-Defense, Rule-Based Threshold, and LinUCB Contextual Bandit."""

from __future__ import annotations

import numpy as np

from backend.simulation.environment.gym_env import CyberDefenseEnv, DefenseAction


class NoDefensePolicy:
    """Upper-bound damage / lower-bound disruption baseline."""

    name = "no_defense"

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray) -> int:
        return int(DefenseAction.NO_OP)


class RuleBasedDefensePolicy:
    """Deterministic SOC threshold policy used as the Phase 9 primary baseline."""

    name = "rule_based"

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray) -> int:
        threat_score, det_conf, unc, focal_tier, comp_ratio, _, _, _, _, ioc_blocked, _ = obs
        # High uncertainty -> gather evidence before disrupting
        if unc > 0.55:
            return int(DefenseAction.REQUEST_EVIDENCE)
        if threat_score < 0.35 or det_conf < 0.45:
            return int(DefenseAction.NO_OP)
        if ioc_blocked < 0.5 and threat_score >= 0.55:
            return int(DefenseAction.RECOMMEND_BLOCK_IOC)
        if comp_ratio > 0.0 and threat_score >= 0.70:
            if action_mask[DefenseAction.RECOMMEND_ISOLATE_ENDPOINT] > 0.5:
                return int(DefenseAction.RECOMMEND_ISOLATE_ENDPOINT)
            return int(DefenseAction.ESCALATE_HUMAN_APPROVAL)
        return int(DefenseAction.RECOMMEND_RATE_LIMIT)


class ContextualBanditPolicy:
    """Disjoint LinUCB contextual bandit learning context-aware defensive actions."""

    name = "contextual_bandit_linucb"

    def __init__(self, *, obs_dim: int = CyberDefenseEnv.OBSERVATION_DIM, alpha: float = 0.8) -> None:
        self.obs_dim = obs_dim
        self.n_actions = CyberDefenseEnv.NUM_ACTIONS
        self.alpha = alpha
        self.a_mats = [np.eye(obs_dim, dtype=np.float64) for _ in range(self.n_actions)]
        self.b_vecs = [np.zeros(obs_dim, dtype=np.float64) for _ in range(self.n_actions)]

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, *, explore: bool = True) -> int:
        x = np.asarray(obs, dtype=np.float64)
        best_action = int(DefenseAction.NO_OP)
        best_val = -np.inf
        for a in range(self.n_actions):
            if action_mask[a] < 0.5:
                continue
            a_inv = np.linalg.inv(self.a_mats[a])
            theta = a_inv @ self.b_vecs[a]
            bonus = self.alpha * np.sqrt(max(float(x @ a_inv @ x), 0.0)) if explore else 0.0
            score = float(theta @ x) + bonus
            if score > best_val:
                best_val = score
                best_action = a
        return best_action

    def update(self, obs: np.ndarray, action: int, reward: float) -> None:
        x = np.asarray(obs, dtype=np.float64)
        self.a_mats[action] += np.outer(x, x)
        self.b_vecs[action] += reward * x

    def train(self, env: CyberDefenseEnv, *, episodes: int = 40, seed: int = 42) -> ContextualBanditPolicy:
        scenarios = list(type(env.scenario))
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep, scenario=scenarios[ep % len(scenarios)])
            done = False
            while not done:
                mask = env.action_mask()
                act = self.select_action(obs, mask, explore=True)
                next_obs, reward, term, trunc, _ = env.step(act)
                self.update(obs, act, reward)
                obs = next_obs
                done = term or trunc
        return self
