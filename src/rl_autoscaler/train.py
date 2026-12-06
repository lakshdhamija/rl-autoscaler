"""Train a PPO agent (Stable-Baselines3) that sets the Kubernetes autoscaler's target, and run it like any other policy."""

from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np

from rl_autoscaler.data import HUAWEI, episodes
from rl_autoscaler.env import AutoscaleEnv, ClusterConfig
from rl_autoscaler.policies import ThresholdPolicy, rollout

# The agent sees yesterday and last week: 7 history days, last week's next 10 minutes in the observation.
WEEKLY = replace(ClusterConfig(), history_days=7, lastweek_window=10)
# Calibrated servers: each episode boots in 0 (pods: Huawei cold starts, 99% under 15 s) to 6 minutes (VMs), and
# requests have their real per-minute cost (data.request_cost). 3 and 5 minutes are kept for testing only.
TRAIN_BOOT_DELAYS = (0, 1, 2, 4, 6)
TEST_BOOT_DELAYS = (0, 1, 2, 3, 4, 5, 6)
CALIBRATED = replace(WEEKLY, boot_delays=TRAIN_BOOT_DELAYS)
ALL_DATA = ("azure",) + HUAWEI
# Domains for balanced training and for keeping one whole domain out of training (leave-one-domain-out).
DOMAINS = {"azure": ("azure",), "huawei": HUAWEI}
HEADROOM_TARGETS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# Learning algorithms: (package, class, network). RecurrentPPO is PPO with an LSTM, so it can remember the day so far.
ALGOS = {"ppo": ("stable_baselines3", "PPO", "MlpPolicy"), "dqn": ("stable_baselines3", "DQN", "MlpPolicy"),
         "rppo": ("sb3_contrib", "RecurrentPPO", "MlpLstmPolicy")}


def algo_class(algo):
    import importlib

    package, name, _ = ALGOS[algo]
    return getattr(importlib.import_module(package), name)


def real_traffic(domains, history_days, bad_days=0.0, cost=False):
    """Each episode is a real training day (with its history days). domains is a list of groups of datasets: an
    episode first picks a group, each with the same chance, then a day from it, so a small group is not drowned out.

    bad_days: share of episodes where yesterday or last week (history_days = 7) is changed, so the agent
    learns that history can mislead (domain randomization): that day is scaled by a random factor from
    0.1x to 5x, or set to zero (an outage or a gap in the metrics). The day the agent acts on never changes.
    cost: traces carry their real request cost (data.episodes).
    """
    groups = [[trace for _, trace in episodes("train", datasets, history_days, cost)] for datasets in domains]

    def draw(rng):
        real = groups[rng.integers(len(groups))]
        trace = real[rng.integers(len(real))]
        if not bad_days or rng.random() >= bad_days:
            return trace
        requests, request_cost = trace if cost else (trace, None)
        requests = requests.copy()
        day = history_days - rng.choice([1, 7])  # yesterday or last week
        factor = 0.0 if rng.random() < 0.25 else np.exp(rng.uniform(np.log(0.1), np.log(5.0)))
        requests[day * 1440:(day + 1) * 1440] *= factor
        return (requests, request_cost) if cost else requests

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


def train(late_penalty, seed, steps, n_envs=8, bad_days=0.0, config=WEEKLY, cost=False, checkpoint=None,
          on_save=None, save_every=250_000, domains=(ALL_DATA,), ppo=None, algo="ppo"):
    """Train one agent on real training days of every dataset (WEEKLY observation, or CALIBRATED with cost=True).
    late_penalty sets the cost against late-requests trade-off; bad_days is the share of episodes with misleading
    history.
    domains: groups of datasets to train on, each drawn equally often (real_traffic); by default one group of all.
    ppo: Stable-Baselines3 PPO settings to use instead of its defaults (scripts/tune.py), plus net_arch.
    algo: "ppo", "dqn" or "rppo" (ALGOS), each with its library defaults; DQN keeps 300k steps of experience.
    checkpoint: folder where progress is saved every save_every steps and at the end. If it already holds a save, the
    run continues from it, so a run restarted midway (a Modal preemption) does not start over. A continued run is not
    step-for-step identical to an uninterrupted one (the half-collected batch of experience is lost). on_save runs
    after each save with the steps done so far (a Modal volume commit)."""
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    torch.set_num_threads(1)  # the network is small; more threads only add overhead
    config = replace(config, late_penalty=late_penalty)
    traffic = real_traffic(domains, config.history_days, bad_days, cost)
    venv = make_vec_env(lambda: HeadroomEnv(AutoscaleEnv(traffic, config)), n_envs=n_envs, seed=seed)
    ppo = dict(ppo or {})
    gamma, arch = ppo.pop("gamma", 0.99), ppo.pop("net_arch", None)
    saved = Path(checkpoint) if checkpoint else None
    if saved and (saved / "model.zip").exists():
        venv = VecNormalize.load(saved / "vecnormalize.pkl", venv)  # the reward scale learned so far
        # shortcut: DQN's stored experience is not saved, so a continued DQN run starts with an empty buffer;
        # save it (model.save_replay_buffer, ~90 MB) if preemptions turn out to hurt DQN.
        model = algo_class(algo).load(saved / "model.zip", env=venv, device="cpu")
    else:
        # Observations are already scaled by cluster capacity; only the reward needs scaling.
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=gamma)
        if algo == "dqn":
            ppo.setdefault("buffer_size", 300_000)  # the 1M default needs ~300 MB of memory
        model = algo_class(algo)(ALGOS[algo][2], venv, gamma=gamma, seed=seed, verbose=0, device="cpu",
                                 policy_kwargs={"net_arch": arch} if arch else None, **ppo)
        if algo != "dqn":  # start close to HPA: the 70% target half the time
            model.policy.action_net.bias.data[HEADROOM_TARGETS.index(0.7)] = np.log(venv.action_space.n - 1)

    def save():
        saved.mkdir(parents=True, exist_ok=True)
        model.save(saved / "model.zip")
        venv.save(saved / "vecnormalize.pkl")
        if on_save:
            on_save(model.num_timesteps)

    class SaveProgress(BaseCallback):
        def _on_step(self):
            if saved and self.num_timesteps % save_every < n_envs:
                save()
            return True

    if steps > model.num_timesteps:
        model.learn(total_timesteps=steps - model.num_timesteps, reset_num_timesteps=False, callback=SaveProgress())
    if saved:
        save()
    return model


def score(make_policy, split, dataset="azure", config=None, change=None, cost=False):
    """Run a policy on every episode of a split. Returns server-minutes per day and late/dropped %, and per app
    [server-minutes, late, dropped, requests, days], so results can be resampled by app (scripts/evaluate.py).
    change: optional function applied to each trace before the run (scripts/stress.py).
    cost: traces carry their real request cost (data.episodes)."""
    config = config or ClusterConfig()
    traces = episodes(split, dataset, config.history_days, cost)
    if change:
        traces = [(name, change(trace)) for name, trace in traces]
    apps = {}
    for name, trace in traces:
        rows = rollout(AutoscaleEnv(trace, config), make_policy())
        totals = [sum(r[k] for r in rows) for k in ("cost", "late", "dropped", "load")]
        app = apps.get(app_name(name), [0.0, 0.0, 0.0, 0.0, 0])
        apps[app_name(name)] = [a + b for a, b in zip(app, totals + [1])]
    cost, late, dropped, load, days = (sum(x) for x in zip(*apps.values()))
    return {"cost_per_day": cost / days, "late_pct": 100 * late / load, "dropped_pct": 100 * dropped / load,
            "apps": apps}


def app_name(episode):
    """The app of an episode name such as "a1b2c3d4 day 9"."""
    return episode.rsplit(" day ", 1)[0]


class PPOPolicy:
    """A trained agent with the same reset/act interface as ThresholdPolicy."""

    def __init__(self, model):
        self.model = model
        self.headroom = Headroom()

    def reset(self):
        self.headroom.reset()
        self.state, self.start = None, np.ones(1, dtype=bool)  # RecurrentPPO's memory; PPO and DQN ignore it

    def act(self, env):
        choice, self.state = self.model.predict(env._obs(), state=self.state, episode_start=self.start, deterministic=True)
        self.start = np.zeros(1, dtype=bool)
        return self.headroom.action(env, int(choice))
