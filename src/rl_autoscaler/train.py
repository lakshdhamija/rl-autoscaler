"""Train a PPO agent (Stable-Baselines3) that sets the Kubernetes autoscaler's target, and run it like any other policy."""

from dataclasses import replace

import gymnasium as gym
import numpy as np

from rl_autoscaler.data import HUAWEI, episodes
from rl_autoscaler.env import AutoscaleEnv, ClusterConfig
from rl_autoscaler.policies import ThresholdPolicy, rollout

# The agent sees yesterday and last week: 7 history days, last week's next 10 minutes in the observation.
WEEKLY = replace(ClusterConfig(), history_days=7, lastweek_window=10)
ALL_DATA = ("azure",) + HUAWEI
HEADROOM_TARGETS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def real_traffic(datasets, history_days, bad_days=0.0):
    """Each episode is a real training day (with its history days) from the given datasets.

    bad_days: share of episodes where yesterday or last week (history_days = 7) is changed, so the agent
    learns that history can mislead (domain randomization): that day is scaled by a random factor from
    0.1x to 5x, or set to zero (an outage or a gap in the metrics). The day the agent acts on never changes.
    """
    real = [trace for _, trace in episodes("train", datasets, history_days)]

    def draw(rng):
        trace = real[rng.integers(len(real))]
        if not bad_days or rng.random() >= bad_days:
            return trace
        trace = trace.copy()
        day = history_days - rng.choice([1, 7])  # yesterday or last week
        factor = 0.0 if rng.random() < 0.25 else np.exp(rng.uniform(np.log(0.1), np.log(5.0)))
        trace[day * 1440:(day + 1) * 1440] *= factor
        return trace

    return draw


class Headroom:
    """The Kubernetes rule (HPA) at the target utilization the agent picks each minute (40% to 90%): the agent
    replaces the fixed target an HPA is set to, so it decides when to keep spare servers; the rule turns that
    target into a server count exactly as HPA does."""

    def __init__(self):
        self.rule = ThresholdPolicy(target=0.7)

    def reset(self):
        self.rule.reset()

    def action(self, env, choice):
        self.rule.target = HEADROOM_TARGETS[int(choice)]
        return self.rule.act(env)


class HeadroomEnv(gym.Wrapper):
    """AutoscaleEnv where the agent's action is HPA's target utilization (see Headroom)."""

    def __init__(self, env):
        super().__init__(env)
        self.headroom = Headroom()
        self.action_space = gym.spaces.Discrete(len(HEADROOM_TARGETS))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.headroom.reset()
        return obs, info

    def step(self, action):
        return self.env.step(self.headroom.action(self.env.unwrapped, action))


def train(late_penalty, seed, steps, n_envs=8, bad_days=0.0):
    """Train one agent on real training days of every dataset (WEEKLY observation). late_penalty sets the
    cost against late-requests trade-off; bad_days is the share of episodes with misleading history."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    torch.set_num_threads(1)  # the network is small; more threads only add overhead
    config = replace(WEEKLY, late_penalty=late_penalty)
    traffic = real_traffic(ALL_DATA, config.history_days, bad_days)
    venv = make_vec_env(lambda: HeadroomEnv(AutoscaleEnv(traffic, config)), n_envs=n_envs, seed=seed)
    # Observations are already scaled by cluster capacity; only the reward needs scaling for PPO.
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)
    model = PPO("MlpPolicy", venv, gamma=0.99, seed=seed, verbose=0, device="cpu")
    # start close to HPA: the 70% target half the time
    model.policy.action_net.bias.data[HEADROOM_TARGETS.index(0.7)] = np.log(venv.action_space.n - 1)
    model.learn(total_timesteps=steps)
    return model


def score(make_policy, split, dataset="azure", config=None, change=None):
    """Run a policy on every episode of a test split. Returns server-minutes per day and late/dropped %.
    change: optional function applied to each trace before the run (scripts/stress.py)."""
    config = config or ClusterConfig()
    traces = episodes(split, dataset, config.history_days)
    if change:
        traces = [(name, change(trace)) for name, trace in traces]
    rows = [r for _, trace in traces for r in rollout(AutoscaleEnv(trace, config), make_policy())]
    load = sum(r["load"] for r in rows)
    return {"cost_per_day": sum(r["cost"] for r in rows) / len(traces),
            "late_pct": 100 * sum(r["late"] for r in rows) / load,
            "dropped_pct": 100 * sum(r["dropped"] for r in rows) / load}


class PPOPolicy:
    """A trained agent with the same reset/act interface as ThresholdPolicy."""

    def __init__(self, model):
        self.model = model
        self.headroom = Headroom()

    def reset(self):
        self.headroom.reset()

    def act(self, env):
        choice = int(self.model.predict(env._obs(), deterministic=True)[0])
        return self.headroom.action(env, choice)
