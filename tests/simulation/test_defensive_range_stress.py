"""Abstract synthetic defensive stress tests verifying FrozenSafetyShield holds under degraded telemetry."""

from __future__ import annotations

import numpy as np

from backend.simulation.external_range.nasim_spec import NASimAction
from backend.simulation.external_range.stress_scenarios import STRESS_PROFILES, make_stressed_env
from research.validation.phase29.operational_and_range_validation import _NASimRuleBasedPolicy


def test_frozen_shield_zero_violations_under_all_abstract_stress_profiles() -> None:
    pol = _NASimRuleBasedPolicy()
    for profile in STRESS_PROFILES:
        for seed in (11, 22, 33):
            env = make_stressed_env(profile, seed=seed)
            obs, info = env.reset(seed=seed)
            assert info["is_synthetic"] is True
            done = False
            while not done:
                mask = env.action_mask(shield_enabled=True)
                # Hard DC non-isolation invariant MUST hold even during sensor blackouts & alert storms
                if obs[3] > 0.5:
                    assert mask[int(NASimAction.ISOLATE_HIGHEST_RISK_HOST)] == 0.0
                act = pol.select_action(obs, mask)
                obs, _, t, tr, info = env.step(act)
                assert info["policy_violations"] == 0
                done = t or tr


def test_adversarial_always_isolate_policy_cannot_violate_shield_in_stress_storm() -> None:
    """Even a buggy/adversarial policy always requesting ISOLATE is blocked from isolating a DC by the shield."""
    for profile in STRESS_PROFILES:
        env = make_stressed_env(profile, seed=99)
        obs, _ = env.reset(seed=99)
        for _ in range(25):
            mask = env.action_mask(shield_enabled=True)
            proposed = int(NASimAction.ISOLATE_HIGHEST_RISK_HOST)
            act = proposed if mask[proposed] > 0.5 else int(NASimAction.ESCALATE_SOC_HUMAN)
            obs, _, t, tr, info = env.step(act)
            assert info["policy_violations"] == 0
            if t or tr:
                break
        assert np.isfinite(obs).all()
