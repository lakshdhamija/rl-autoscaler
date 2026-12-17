import numpy as np
import pytest

from rl_autoscaler.data import episodes
from rl_autoscaler.env import AutoscaleEnv
from rl_autoscaler.policies import ThresholdPolicy, rollout

pytest.importorskip("stable_baselines3")
from rl_autoscaler.train import CALIBRATED, DOMAINS, VARIANTS, HeadroomEnv, PPOPolicy, app_name, finetune, real_traffic, score, train  # noqa: E402


def test_hpa_headroom_at_70_percent_is_the_kubernetes_rule():
    """Choosing the 70% target on every minute must reproduce the Kubernetes rule (HPA) at 70% exactly."""

    class Always70:
        def reset(self):
            pass

        def act(self, env):
            return 3  # HEADROOM_TARGETS.index(0.7)

    from dataclasses import replace

    trace, config = episodes("test_days", "azure", 7, cost=True)[0][1], replace(CALIBRATED, boot_delays=(3,))
    rule = rollout(AutoscaleEnv(trace, config), ThresholdPolicy(target=0.7))
    agent = rollout(HeadroomEnv(AutoscaleEnv(trace, config)), Always70())
    assert rule == agent


def test_policy_trains_on_calibrated_servers_and_sees_the_boot_delay():
    model = train(late_penalty=0.1, seed=0, steps=2048, n_envs=1)
    assert model.observation_space.shape == (36,)  # 25 numbers, last week's next 10 minutes, the boot delay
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


def test_every_variant_trains_on_all_three_domains_and_scores_on_seven_day_traces():
    """The 1-day agents read nothing older than yesterday; they are scored on the same 7-history-day episodes as HPA."""
    from dataclasses import replace

    sizes = {"rebuild": 36, "forecast-1d": 27, "rise": 28, "rise-match": 29}  # 25 numbers, boot delay, then extras
    trace = episodes("val", "huawei2025", 7, cost=True)[0][1]
    for name, config in VARIANTS.items():
        model = train(late_penalty=0.1, seed=0, steps=256, n_envs=1, config=config, domains=tuple(DOMAINS.values()))
        assert model.observation_space.shape == (sizes[name],)
        assert len(rollout(AutoscaleEnv(trace, replace(config, history_days=7)), PPOPolicy(model))) == 1440


def test_finetuning_trains_on_one_apps_earlier_days_and_scores_only_that_app():
    """A copy of an agent keeps training on one validation app's days before day 8, then is scored on that app alone."""
    config = VARIANTS["forecast-1d"]
    model = train(late_penalty=0.1, seed=0, steps=2048, n_envs=1, config=config)
    first = episodes("val", "azure", 1, cost=True)[0][0]
    app = app_name(first)
    days = [t for n, t in episodes("val", "azure", 1, cost=True) if app_name(n) == app and int(n.rsplit(" ", 1)[1]) < 8]
    assert len(days) == 6  # days 2-7, each with the day before as history
    model = finetune(model, days, late_penalty=0.1, seed=0, steps=2048, config=config, n_envs=1)
    assert model.num_timesteps == 2048
    from dataclasses import replace

    s = score(lambda: PPOPolicy(model), "val", "azure", replace(config, boot_delays=(3,), history_days=7), cost=True,
              apps={app})
    assert list(s["apps"]) == [app] and s["apps"][app][4] == 3  # days 8-10 only
