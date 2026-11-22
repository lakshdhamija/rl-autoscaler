import numpy as np
import pytest

from rl_autoscaler.data import episodes
from rl_autoscaler.env import AutoscaleEnv
from rl_autoscaler.policies import SeasonalPolicy, ThresholdPolicy, rollout

pytest.importorskip("stable_baselines3")
from rl_autoscaler.train import (WEEKLY, HeadroomEnv, PPOPolicy, ResidualEnv, mixed_traffic,  # noqa: E402
                                 real_traffic, train)


def test_mixed_traffic_draws_both_kinds():
    draw = mixed_traffic()
    rng = np.random.default_rng(0)
    traces = [draw(rng) for _ in range(40)]
    assert all(len(t) == 2880 for t in traces)
    real = {id(t) for t in traces}  # real days are reused objects, synthetic days are new arrays
    assert 1 < len(real) < 40


def test_trained_policy_runs_a_day():
    """Tiny training run: checks the pieces fit together, not that the agent learns."""
    model = train(late_penalty=0.01, seed=0, steps=2048, n_envs=1)
    rows = rollout(AutoscaleEnv(np.full(2880, 6000.0)), PPOPolicy(model))
    assert len(rows) == 1440


def test_residual_with_no_adjustment_is_the_rule():
    """Action 5 (adjust by 0) on every minute must reproduce the "same time yesterday" rule exactly."""

    class NoAdjustment:
        def reset(self):
            pass

        def act(self, env):
            return 5

    trace = episodes("test_days")[0][1]
    rule = rollout(AutoscaleEnv(trace), SeasonalPolicy(target=0.7))
    residual = rollout(ResidualEnv(AutoscaleEnv(trace)), NoAdjustment())
    assert rule == residual


def test_trained_residual_policy_runs_a_day():
    model = train(late_penalty=0.01, seed=0, steps=2048, n_envs=1, kind="residual")
    assert model.observation_space.shape == (26,)  # the rule's action is the extra number
    rows = rollout(AutoscaleEnv(np.full(2880, 6000.0)), PPOPolicy(model, "residual"))
    assert len(rows) == 1440


def test_hpa_headroom_at_70_percent_is_the_kubernetes_rule():
    """Choosing the 70% target on every minute must reproduce the Kubernetes rule (HPA) at 70% exactly."""

    class Always70:
        def reset(self):
            pass

        def act(self, env):
            return 3  # HEADROOM_TARGETS.index(0.7)

    trace = episodes("test_days", "azure", 7)[0][1]
    rule = rollout(AutoscaleEnv(trace, WEEKLY), ThresholdPolicy(target=0.7))
    agent = rollout(HeadroomEnv(AutoscaleEnv(trace, WEEKLY)), Always70())
    assert rule == agent


def test_bad_days_change_only_yesterday_or_last_week():
    clean = {t[7 * 1440:].tobytes(): t for _, t in episodes("train", "azure", 7)}
    draw = real_traffic(("azure",), 7, bad_days=1.0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        trace = draw(rng)
        original = clean[trace[7 * 1440:].tobytes()]  # the day the agent acts on is never changed
        changed = [d for d in range(7) if not np.array_equal(trace[d * 1440:(d + 1) * 1440], original[d * 1440:(d + 1) * 1440])]
        assert changed in ([0], [6])


def test_weekly_hpa_policy_trains_with_bad_days_and_runs():
    model = train(late_penalty=0.1, seed=0, steps=2048, n_envs=1, kind="hpa", weekly=True, bad_days=0.3)
    assert model.observation_space.shape == (35,)  # 25 numbers plus last week's next 10 minutes
    rows = rollout(AutoscaleEnv(np.full(8 * 1440, 6000.0), WEEKLY), PPOPolicy(model, "hpa"))
    assert len(rows) == 1440
