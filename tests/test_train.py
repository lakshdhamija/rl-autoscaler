import numpy as np
import pytest

from rl_autoscaler.data import episodes
from rl_autoscaler.env import AutoscaleEnv
from rl_autoscaler.policies import ThresholdPolicy, rollout

pytest.importorskip("stable_baselines3")
from rl_autoscaler.train import WEEKLY, HeadroomEnv, PPOPolicy, real_traffic, train  # noqa: E402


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


def test_policy_trains_with_bad_days_and_runs_a_week_trace():
    model = train(late_penalty=0.1, seed=0, steps=2048, n_envs=1, bad_days=0.3)
    assert model.observation_space.shape == (35,)  # 25 numbers plus last week's next 10 minutes
    rows = rollout(AutoscaleEnv(np.full(8 * 1440, 6000.0), WEEKLY), PPOPolicy(model))
    assert len(rows) == 1440
