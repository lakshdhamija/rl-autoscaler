"""Train a PPO autoscaler (Stable-Baselines3) and run it like any other policy."""

from dataclasses import replace

import gymnasium as gym
import numpy as np

from rl_autoscaler.data import HUAWEI, episodes, train_series
from rl_autoscaler.env import AutoscaleEnv, ClusterConfig
from rl_autoscaler.policies import SeasonalPolicy, ThresholdPolicy
from rl_autoscaler.traffic import FittedTraffic

# The agent sees yesterday and last week: 7 history days, last week's next 10 minutes in the observation.
WEEKLY = replace(ClusterConfig(), history_days=7, lastweek_window=10)
ALL_DATA = ("azure",) + HUAWEI
HEADROOM_TARGETS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def mixed_traffic():
    """Each episode is a real training day or a fitted synthetic day, 50/50.

    Real days keep the agent close to real traffic; synthetic days stop it memorizing
    the 126 real training episodes. Unseen days and held-out apps are never used here.
    """
    real = [trace for _, trace in episodes("train")]
    fitted = FittedTraffic(train_series())

    def draw(rng):
        return real[rng.integers(len(real))] if rng.random() < 0.5 else fitted(rng)

    return draw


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


class Residual:
    """The "same time yesterday" rule at a 70% target, plus the agent's adjustment of -5..+5 servers to its action.

    Residual policy learning (Silver et al. 2018, Johannink et al. 2019): the agent starts from a
    good rule and learns only the correction, instead of learning to scale from nothing.
    """

    def __init__(self):
        self.rule = SeasonalPolicy(target=0.7)

    def reset(self):
        self.rule.reset()

    def observe(self, env, obs):
        """Ask the rule for its action and add it to the observation, scaled to -1..1."""
        m = env.config.max_step
        self.base = self.rule.act(env)
        return np.append(obs, (self.base - m) / m).astype(np.float32)

    def action(self, env, adjustment):
        m = env.config.max_step
        return int(np.clip(self.base + int(adjustment) - m, 0, 2 * m))


class ResidualEnv(gym.Wrapper):
    """AutoscaleEnv where the agent's action adjusts the rule's action (see Residual)."""

    def __init__(self, env):
        super().__init__(env)
        self.residual = Residual()
        space = env.observation_space
        self.observation_space = gym.spaces.Box(np.append(space.low, -1).astype(np.float32), np.append(space.high, 1).astype(np.float32))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.residual.reset()
        return self.residual.observe(self.env.unwrapped, obs), info

    def step(self, action):
        env = self.env.unwrapped
        obs, reward, terminated, truncated, info = self.env.step(self.residual.action(env, action))
        return self.residual.observe(env, obs), reward, terminated, truncated, info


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


WRAPPERS = {"plain": None, "residual": ResidualEnv, "hpa": HeadroomEnv}


def train(late_penalty, seed, steps, n_envs=8, kind="plain", weekly=False, bad_days=0.0):
    """Train one PPO agent. late_penalty sets the cost against late-requests trade-off.
    kind: "plain" learns from scratch, "residual" corrects the "same time yesterday" rule by -5..+5 servers,
    "hpa" picks the Kubernetes rule's (HPA) target utilization each minute.
    weekly=True trains on real days of every dataset with yesterday and last week in the observation (WEEKLY),
    with bad_days of them changed (see real_traffic); otherwise Azure plus fitted synthetic days."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    torch.set_num_threads(1)  # the network is small; more threads only add overhead
    config = replace(WEEKLY if weekly else ClusterConfig(), late_penalty=late_penalty)
    traffic = real_traffic(ALL_DATA, config.history_days, bad_days) if weekly else mixed_traffic()
    wrap = WRAPPERS[kind]
    make = (lambda: wrap(AutoscaleEnv(traffic, config))) if wrap else (lambda: AutoscaleEnv(traffic, config))
    venv = make_vec_env(make, n_envs=n_envs, seed=seed)
    # Observations are already scaled by cluster capacity; only the reward needs scaling for PPO.
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)
    model = PPO("MlpPolicy", venv, gamma=0.99, seed=seed, verbose=0, device="cpu")
    # start close to the rule: "no adjustment" (residual) or the 70% target (hpa) half the time
    start = {"residual": config.max_step, "hpa": HEADROOM_TARGETS.index(0.7)}.get(kind)
    if start is not None:
        model.policy.action_net.bias.data[start] = np.log(venv.action_space.n - 1)
    model.learn(total_timesteps=steps)
    return model


def score(make_policy, split, dataset="azure", config=None, change=None):
    """Run a policy on every episode of a test split. Returns server-minutes per day and late/dropped %.
    change: optional function applied to each trace before the run (scripts/stress.py)."""
    from rl_autoscaler.policies import rollout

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
    """A trained PPO model with the same reset/act interface as the baselines in policies.py.
    kind must match the kind the model was trained with."""

    def __init__(self, model, kind="plain"):
        self.model = model
        self.helper = {"plain": None, "residual": Residual, "hpa": Headroom}[kind]
        self.helper = self.helper() if self.helper else None

    def reset(self):
        if self.helper:
            self.helper.reset()

    def act(self, env):
        obs = env._obs()
        if isinstance(self.helper, Residual):
            obs = self.helper.observe(env, obs)
        choice = int(self.model.predict(obs, deterministic=True)[0])
        return self.helper.action(env, choice) if self.helper else choice

