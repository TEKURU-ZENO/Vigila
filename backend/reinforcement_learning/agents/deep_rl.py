"""PyTorch DQN, PPO, and Lagrangian Constrained Safe PPO defense agents with Policy Shielding (R3)."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

from backend.simulation.environment.gym_env import CyberDefenseEnv
from backend.simulation.network_twin.twin import AttackScenario


class _QNet(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNDefenseAgent:
    """Deep Q-Network with experience replay, target network, and action-mask shielding."""

    name = "dqn"

    def __init__(self, *, obs_dim: int = CyberDefenseEnv.OBSERVATION_DIM, seed: int = 42) -> None:
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.num_actions = CyberDefenseEnv.NUM_ACTIONS
        self.q_net = _QNet(obs_dim, self.num_actions)
        self.target_net = _QNet(obs_dim, self.num_actions)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.opt = torch.optim.Adam(self.q_net.parameters(), lr=3e-3)
        self.replay: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=4000)

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, *, epsilon: float = 0.0) -> int:
        valid = np.where(action_mask > 0.5)[0]
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.choice(valid))
        with torch.no_grad():
            q_vals = self.q_net(torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)).squeeze(0).numpy()
        masked_q = np.where(action_mask > 0.5, q_vals, -1e9)
        return int(np.argmax(masked_q))

    def train(self, env: CyberDefenseEnv, *, episodes: int = 50, seed: int = 42) -> DQNDefenseAgent:
        scenarios = list(AttackScenario)
        gamma = 0.95
        batch_size = 32
        for ep in range(episodes):
            eps = max(0.05, 0.5 * (1.0 - ep / max(episodes, 1)))
            obs, _ = env.reset(seed=seed + ep, scenario=scenarios[ep % len(scenarios)])
            done = False
            while not done:
                mask = env.action_mask()
                act = self.select_action(obs, mask, epsilon=eps)
                next_obs, reward, term, trunc, _ = env.step(act)
                done = term or trunc
                self.replay.append((obs, act, reward, next_obs, done))
                obs = next_obs

                if len(self.replay) >= batch_size:
                    idxs = self.rng.choice(len(self.replay), size=batch_size, replace=False)
                    batch = [self.replay[int(i)] for i in idxs]
                    s = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32)
                    a = torch.tensor([b[1] for b in batch], dtype=torch.long).unsqueeze(1)
                    r = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                    ns = torch.tensor(np.array([b[3] for b in batch]), dtype=torch.float32)
                    d = torch.tensor([float(b[4]) for b in batch], dtype=torch.float32)

                    q_pred = self.q_net(s).gather(1, a).squeeze(1)
                    with torch.no_grad():
                        q_next = self.target_net(ns).max(dim=1).values
                        target = r + gamma * (1.0 - d) * q_next
                    loss = nn.functional.smooth_l1_loss(q_pred, target)
                    self.opt.zero_grad()
                    loss.backward()
                    self.opt.step()

            if (ep + 1) % 10 == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())
        return self


class _ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, num_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.actor(h), self.critic(h).squeeze(-1)


class PPODefenseAgent:
    """Proximal Policy Optimization (PPO) actor-critic with deterministic Policy Shielding."""

    name = "ppo"

    def __init__(self, *, obs_dim: int = CyberDefenseEnv.OBSERVATION_DIM, seed: int = 42) -> None:
        torch.manual_seed(seed)
        self.num_actions = CyberDefenseEnv.NUM_ACTIONS
        self.ac = _ActorCritic(obs_dim, self.num_actions)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=3e-3)

    def _masked_dist(self, obs_t: torch.Tensor, mask_t: torch.Tensor) -> torch.distributions.Categorical:
        logits, _ = self.ac(obs_t)
        masked_logits = logits.masked_fill(mask_t < 0.5, -1e9)
        return torch.distributions.Categorical(logits=masked_logits)

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray, *, deterministic: bool = True) -> int:
        with torch.no_grad():
            obs_t = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
            mask_t = torch.from_numpy(action_mask.astype(np.float32)).unsqueeze(0)
            dist = self._masked_dist(obs_t, mask_t)
            if deterministic:
                return int(torch.argmax(dist.probs, dim=-1).item())
            return int(dist.sample().item())

    def _update_ppo(
        self,
        states: list[np.ndarray],
        masks: list[np.ndarray],
        actions: list[int],
        old_logprobs: list[float],
        returns: np.ndarray,
        advantages: np.ndarray,
    ) -> None:
        s_t = torch.tensor(np.array(states), dtype=torch.float32)
        m_t = torch.tensor(np.array(masks), dtype=torch.float32)
        a_t = torch.tensor(actions, dtype=torch.long)
        old_lp_t = torch.tensor(old_logprobs, dtype=torch.float32)
        ret_t = torch.tensor(returns, dtype=torch.float32)
        adv_t = torch.tensor(advantages, dtype=torch.float32)
        if adv_t.numel() > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        for _ in range(4):
            logits, values = self.ac(s_t)
            masked_logits = logits.masked_fill(m_t < 0.5, -1e9)
            dist = torch.distributions.Categorical(logits=masked_logits)
            logprobs = dist.log_prob(a_t)
            ratio = torch.exp(torch.clamp(logprobs - old_lp_t, -10.0, 10.0))
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.functional.mse_loss(values, ret_t)
            entropy_bonus = dist.entropy().mean()
            loss = actor_loss + 0.5 * critic_loss - 0.02 * entropy_bonus

            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.ac.parameters(), max_norm=0.5)
            self.opt.step()

    def train(
        self,
        env: CyberDefenseEnv,
        *,
        episodes: int = 80,
        batch_episodes: int = 8,
        seed: int = 42,
    ) -> PPODefenseAgent:
        """Train PPO using multi-episode balanced rollouts spanning all scenarios per update."""
        scenarios = list(AttackScenario)
        gamma = 0.95
        batch_states: list[np.ndarray] = []
        batch_masks: list[np.ndarray] = []
        batch_actions: list[int] = []
        batch_logprobs: list[float] = []
        batch_returns: list[float] = []
        batch_advantages: list[float] = []

        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep, scenario=scenarios[ep % len(scenarios)])
            ep_states: list[np.ndarray] = []
            ep_masks: list[np.ndarray] = []
            ep_actions: list[int] = []
            ep_logprobs: list[float] = []
            ep_rewards: list[float] = []
            ep_values: list[float] = []
            done = False
            while not done:
                mask = env.action_mask()
                with torch.no_grad():
                    obs_t = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
                    mask_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
                    logits, val = self.ac(obs_t)
                    dist = torch.distributions.Categorical(logits=logits.masked_fill(mask_t < 0.5, -1e9))
                    act_t = dist.sample()
                    lp = float(dist.log_prob(act_t).item())
                act = int(act_t.item())
                next_obs, rew, term, trunc, _ = env.step(act)
                ep_states.append(obs)
                ep_masks.append(mask)
                ep_actions.append(act)
                ep_logprobs.append(lp)
                ep_rewards.append(rew)
                ep_values.append(float(val.item()))
                obs = next_obs
                done = term or trunc

            returns_arr = np.zeros(len(ep_rewards), dtype=np.float32)
            running = 0.0
            for i in reversed(range(len(ep_rewards))):
                running = ep_rewards[i] + gamma * running
                returns_arr[i] = running
            adv_arr = returns_arr - np.array(ep_values, dtype=np.float32)

            batch_states.extend(ep_states)
            batch_masks.extend(ep_masks)
            batch_actions.extend(ep_actions)
            batch_logprobs.extend(ep_logprobs)
            batch_returns.extend(returns_arr.tolist())
            batch_advantages.extend(adv_arr.tolist())

            if (ep + 1) % batch_episodes == 0 or ep == episodes - 1:
                self._update_ppo(
                    batch_states,
                    batch_masks,
                    batch_actions,
                    batch_logprobs,
                    np.asarray(batch_returns, dtype=np.float32),
                    np.asarray(batch_advantages, dtype=np.float32),
                )
                batch_states.clear()
                batch_masks.clear()
                batch_actions.clear()
                batch_logprobs.clear()
                batch_returns.clear()
                batch_advantages.clear()
        return self


class ConstrainedSafePPOAgent(PPODefenseAgent):
    """Lagrangian Constrained Safe PPO bounding disruption & false containment + Policy Shield (R3)."""

    name = "constrained_safe_ppo"

    def __init__(
        self,
        *,
        obs_dim: int = CyberDefenseEnv.OBSERVATION_DIM,
        disruption_budget: float = 1.5,
        fp_budget: float = 0.15,
        dual_lr: float = 0.10,
        seed: int = 42,
    ) -> None:
        super().__init__(obs_dim=obs_dim, seed=seed)
        self.disruption_budget = disruption_budget
        self.fp_budget = fp_budget
        self.dual_lr = dual_lr
        self.lambda_disrupt = 0.35
        self.lambda_fp = 1.2

    def train(
        self,
        env: CyberDefenseEnv,
        *,
        episodes: int = 80,
        batch_episodes: int = 8,
        seed: int = 42,
    ) -> ConstrainedSafePPOAgent:
        """Train Constrained Safe PPO using multi-episode balanced rollouts and dual ascent."""
        scenarios = list(AttackScenario)
        gamma = 0.95
        batch_states: list[np.ndarray] = []
        batch_masks: list[np.ndarray] = []
        batch_actions: list[int] = []
        batch_logprobs: list[float] = []
        batch_returns: list[float] = []
        batch_advantages: list[float] = []
        batch_disrupt_costs: list[float] = []
        batch_fp_costs: list[float] = []

        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep, scenario=scenarios[ep % len(scenarios)])
            ep_states: list[np.ndarray] = []
            ep_masks: list[np.ndarray] = []
            ep_actions: list[int] = []
            ep_logprobs: list[float] = []
            ep_penalized_rewards: list[float] = []
            ep_values: list[float] = []
            ep_disrupt = 0.0
            ep_fp = 0.0
            done = False

            while not done:
                mask = env.action_mask()
                with torch.no_grad():
                    obs_t = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
                    mask_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
                    logits, val = self.ac(obs_t)
                    dist = torch.distributions.Categorical(logits=logits.masked_fill(mask_t < 0.5, -1e9))
                    act_t = dist.sample()
                    lp = float(dist.log_prob(act_t).item())
                act = int(act_t.item())
                next_obs, rew, term, trunc, info = env.step(act)
                c_dis = float(info["cost_disruption"])
                c_fp = float(info["cost_false_containment"])
                ep_disrupt += c_dis
                ep_fp += c_fp

                safe_rew = rew - self.lambda_disrupt * c_dis - self.lambda_fp * c_fp
                ep_states.append(obs)
                ep_masks.append(mask)
                ep_actions.append(act)
                ep_logprobs.append(lp)
                ep_penalized_rewards.append(safe_rew)
                ep_values.append(float(val.item()))
                obs = next_obs
                done = term or trunc

            returns_arr = np.zeros(len(ep_penalized_rewards), dtype=np.float32)
            running = 0.0
            for i in reversed(range(len(ep_penalized_rewards))):
                running = ep_penalized_rewards[i] + gamma * running
                returns_arr[i] = running
            adv_arr = returns_arr - np.array(ep_values, dtype=np.float32)

            batch_states.extend(ep_states)
            batch_masks.extend(ep_masks)
            batch_actions.extend(ep_actions)
            batch_logprobs.extend(ep_logprobs)
            batch_returns.extend(returns_arr.tolist())
            batch_advantages.extend(adv_arr.tolist())
            batch_disrupt_costs.append(ep_disrupt)
            batch_fp_costs.append(ep_fp)

            if (ep + 1) % batch_episodes == 0 or ep == episodes - 1:
                self._update_ppo(
                    batch_states,
                    batch_masks,
                    batch_actions,
                    batch_logprobs,
                    np.asarray(batch_returns, dtype=np.float32),
                    np.asarray(batch_advantages, dtype=np.float32),
                )
                mean_dis = float(np.mean(batch_disrupt_costs))
                mean_fp = float(np.mean(batch_fp_costs))
                self.lambda_disrupt = max(
                    0.0, min(6.0, self.lambda_disrupt + self.dual_lr * (mean_dis - self.disruption_budget))
                )
                self.lambda_fp = max(0.0, min(6.0, self.lambda_fp + self.dual_lr * (mean_fp - self.fp_budget)))
                batch_states.clear()
                batch_masks.clear()
                batch_actions.clear()
                batch_logprobs.clear()
                batch_returns.clear()
                batch_advantages.clear()
                batch_disrupt_costs.clear()
                batch_fp_costs.clear()
        return self
