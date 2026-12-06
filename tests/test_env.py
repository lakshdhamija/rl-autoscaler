import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_autoscaler.data import episodes, load
from rl_autoscaler.env import AutoscaleEnv, ClusterConfig
from rl_autoscaler.policies import ThresholdPolicy, _action, rollout

HOLD = ClusterConfig().max_step  # action index for "no change"


class FixedPolicy:
    """Hold a fixed server count (for the queue tests)."""

    def __init__(self, servers):
        self.servers = servers

    def reset(self):
        pass

    def act(self, env):
        return _action(env, self.servers)


@pytest.fixture(scope="module")
def real_day():
    return episodes("test_days")[0][1]  # a real two-day Azure trace


def cfg(**kwargs):
    """Config for short hand-made traces: no yesterday observation."""
    return ClusterConfig(yesterday_window=0, **kwargs)


def totals(rows):
    return [r["running"] + r["booting"] for r in rows]


def test_passes_gymnasium_env_checker(real_day):
    check_env(AutoscaleEnv(real_day), skip_render_check=True)


def test_new_server_serves_only_after_boot_delay_but_is_billed_at_once():
    env = AutoscaleEnv(np.full(5, 100.0), cfg(capacity_per_server=100, boot_delay=3))
    env.reset(seed=0)  # starts with 1 server
    rows = [env.step(HOLD + 1)[4]] + [env.step(HOLD)[4] for _ in range(4)]
    assert [r["running"] for r in rows] == [1, 1, 1, 2, 2]
    assert rows[0]["cost"] == 2.0


def test_scale_down_cancels_booting_servers_first():
    env = AutoscaleEnv(np.full(5, 100.0), cfg(capacity_per_server=100))
    env.reset(seed=0)
    env.step(HOLD + 2)
    info = env.step(HOLD - 1)[4]
    assert (info["running"], info["booting"]) == (1, 1)


def test_overload_queues_requests_and_counts_each_late_request_once():
    env = AutoscaleEnv(np.array([100.0, 150, 150, 0, 0]), cfg(capacity_per_server=100, max_servers=1, timeout_minutes=100))
    rows = rollout(env, FixedPolicy(1))
    assert [r["late"] for r in rows] == [0, 50, 100, 0, 0]
    assert [r["backlog"] for r in rows] == [0, 50, 100, 0, 0]


def test_requests_that_would_wait_past_the_timeout_are_dropped():
    env = AutoscaleEnv(np.array([100.0, 400]), cfg(capacity_per_server=100, max_servers=1, timeout_minutes=1))
    rows = rollout(env, FixedPolicy(1))
    # minute 1: 100 served, 300 late; the queue holds 1 minute of capacity (100), so 200 are dropped
    assert (rows[1]["late"], rows[1]["backlog"], rows[1]["dropped"]) == (300, 100, 200)


def test_every_request_is_served_queued_or_dropped(real_day):
    rows = rollout(AutoscaleEnv(real_day), ThresholdPolicy(), seed=1)
    arrived = sum(r["load"] for r in rows)
    accounted = sum(r["served"] + r["dropped"] for r in rows) + rows[-1]["backlog"]
    assert arrived == pytest.approx(accounted)


def test_yesterday_is_history_and_shows_in_the_observation():
    trace = np.arange(2880, dtype=float)
    env = AutoscaleEnv(trace)
    obs, _ = env.reset(seed=0)
    full = env.config.max_servers * env.config.capacity_per_server
    assert env.t == 1440 and list(env.history) == list(trace[1430:1440])
    assert np.allclose(obs[10:20] * full, trace[0:10])  # yesterday from this time on
    rows = rollout(env, ThresholdPolicy())
    assert len(rows) == 1440  # the agent acts on day 2 only


def test_threshold_scales_to_hpa_target_and_waits_five_minutes_to_scale_down():
    load = np.array([4200.0] * 10 + [420.0] * 10)  # 4200 / (600 * 0.7) = 10 servers, then 1
    n = totals(rollout(AutoscaleEnv(load, cfg()), ThresholdPolicy()))
    assert n[0] == 10
    assert n[11:15] == [10, 10, 10, 10]  # the drop is first seen at minute 11
    assert n[15] == 5  # then it scales down, at most max_step per minute


def test_real_data_split_keeps_test_apps_and_days_apart():
    apps, meta = load()
    assert not set(meta["train_apps"]) & set(meta["test_apps"])
    assert set(apps) == set(meta["train_apps"]) | set(meta["val_apps"]) | set(meta["test_apps"])
    assert all(len(x) == 14 * 1440 for x in apps.values())
    train = {name.split()[0] for name, _ in episodes("train")}
    assert train == set(meta["train_apps"])
    assert all(len(trace) == 2880 for _, trace in episodes("test_apps"))


def test_last_week_needs_seven_history_days():
    with pytest.raises(ValueError):
        AutoscaleEnv(np.full(8 * 1440, 3000.0), ClusterConfig(lastweek_window=10, history_days=1))



def test_a_costlier_request_keeps_the_server_busy_longer():
    # 100 requests at cost 2 are 200 work; one server serves 100 work a minute, so 50 requests are late
    env = AutoscaleEnv((np.full(3, 100.0), np.array([1.0, 2.0, 1.0])),
                       cfg(capacity_per_server=100, max_servers=1, timeout_minutes=100))
    rows = rollout(env, FixedPolicy(1))
    assert [r["load"] for r in rows] == [100, 100, 100]  # requests, not work
    assert [r["late"] for r in rows] == [0, 50, 100]  # minute 2 first serves the 100 work left in the queue


def test_hpa_scales_on_work_so_costlier_requests_get_more_servers():
    n = totals(rollout(AutoscaleEnv((np.full(5, 2100.0), np.full(5, 2.0)), cfg()), ThresholdPolicy()))
    assert n[0] == 10  # 2100 x 2 / (600 x 0.7)


def test_boot_delay_is_drawn_each_episode_and_shown_to_the_agent():
    env = AutoscaleEnv(np.full(5, 100.0), cfg(capacity_per_server=100, boot_delays=(0, 6)))
    seen = set()
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        assert obs[-1] == pytest.approx(env.boot_delay / 10) and obs.shape == env.observation_space.shape
        seen.add(env.boot_delay)
    assert seen == {0, 6}
    env = AutoscaleEnv(np.full(5, 100.0), cfg(capacity_per_server=100, boot_delays=(0,)))
    env.reset(seed=0)
    assert env.step(HOLD + 1)[4]["running"] == 2  # a 0-minute boot serves in the minute it starts


def test_request_cost_is_real_and_borrowed_costs_never_use_test_functions_in_training():
    costs, meta = load("huawei-private-cost")
    for _, (trace, cost) in episodes("train", "huawei-private", 7, cost=True)[:5]:
        assert len(cost) == len(trace) and 0.2 <= cost.min() and cost.max() <= 5
    pool = [costs[a][:1440 * meta["train_days"][1]] for a in meta["train_apps"]]
    for _, (trace, cost) in episodes("train", "azure", 7, cost=True)[:10]:
        assert len(cost) == len(trace)
        assert any(cost.tobytes() in p.tobytes() for p in pool)  # a stretch of a training function's training days


def test_feedback_shows_recent_late_share_and_spare_capacity():
    """With feedback_window, the last two numbers are the late share (x10) and spare capacity of the recent minutes."""
    config = ClusterConfig(min_servers=1, max_servers=1, boot_delay=0, window=2, yesterday_window=0, feedback_window=2)
    env = AutoscaleEnv(np.array([300.0, 1200.0, 1200.0]), config)  # 600 per server
    obs, _ = env.reset()
    assert obs.shape == (2 + 5 + 2,) and list(obs[-2:]) == [0.0, 0.0]
    obs, *_ = env.step(5)  # 300 served, 300 spare
    assert obs[-2:] == pytest.approx([0.0, 0.5])
    obs, *_ = env.step(5)  # 1200 arrive, 600 served, 600 late
    assert obs[-2:] == pytest.approx([10 * 600 / 1500, 300 / 1200])
