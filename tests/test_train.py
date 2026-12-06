import numpy as np
import pytest

from rl_autoscaler.data import episodes
from rl_autoscaler.env import AutoscaleEnv
from rl_autoscaler.policies import ThresholdPolicy, rollout

pytest.importorskip("stable_baselines3")
from rl_autoscaler.train import CALIBRATED, WEEKLY, HeadroomEnv, PPOPolicy, real_traffic, train  # noqa: E402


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
    draw = real_traffic([("azure",)], 7, bad_days=1.0)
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


def test_policy_trains_on_calibrated_servers_and_sees_the_boot_delay():
    model = train(late_penalty=0.1, seed=0, steps=2048, n_envs=1, config=CALIBRATED, cost=True)
    assert model.observation_space.shape == (36,)  # 35 numbers plus the episode's boot delay
    trace = episodes("test_apps", "huawei-private", 7, cost=True)[0][1]
    assert len(rollout(AutoscaleEnv(trace, CALIBRATED), PPOPolicy(model))) == 1440


def test_training_continues_from_a_checkpoint(tmp_path):
    """A run restarted midway (a Modal preemption) continues from its last save instead of starting over."""
    first = train(late_penalty=0.1, seed=0, steps=2048, n_envs=1, checkpoint=tmp_path, save_every=1024)
    assert (tmp_path / "model.zip").exists() and first.num_timesteps == 2048
    resumed = train(late_penalty=0.1, seed=0, steps=4096, n_envs=1, checkpoint=tmp_path)
    assert resumed.num_timesteps == 4096  # 2048 more steps, not 4096 from zero
    again = train(late_penalty=0.1, seed=0, steps=4096, n_envs=1, checkpoint=tmp_path)
    assert again.num_timesteps == 4096  # already finished: no more training


def test_balanced_domains_draw_each_group_equally():
    """A small group of datasets is drawn as often as a big one."""
    draw = real_traffic([("azure",), ("huawei-public", "huawei-private")], 7)
    azure = {t.tobytes() for _, t in episodes("train", "azure", 7)}
    rng = np.random.default_rng(0)
    share = np.mean([draw(rng).tobytes() in azure for _ in range(2000)])
    assert 0.45 < share < 0.55


@pytest.mark.parametrize("algo", ["dqn", "rppo"])
def test_other_algorithms_train_resume_and_run_a_day(algo, tmp_path):
    """DQN and RecurrentPPO train, continue from a checkpoint, and act on a calibrated day (RecurrentPPO keeps memory)."""
    train(late_penalty=0.1, seed=0, steps=512, n_envs=2, config=CALIBRATED, cost=True, checkpoint=tmp_path,
          save_every=256, algo=algo)
    model = train(late_penalty=0.1, seed=0, steps=1024, n_envs=2, config=CALIBRATED, cost=True, checkpoint=tmp_path,
                  algo=algo)
    assert model.num_timesteps == 1024
    trace = episodes("test_apps", "huawei-private", 7, cost=True)[0][1]
    assert len(rollout(AutoscaleEnv(trace, CALIBRATED), PPOPolicy(model))) == 1440
