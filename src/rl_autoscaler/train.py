"""Train a PPO agent (Stable-Baselines3) that sets the Kubernetes autoscaler's target, and run it like any other policy."""

from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np

from rl_autoscaler.data import HUAWEI, episodes
from rl_autoscaler.env import AutoscaleEnv, ClusterConfig
from rl_autoscaler.policies import ThresholdPolicy, rollout

# Calibrated servers: each episode boots in 0 (pods: Huawei cold starts, 99% under 15 s) to 6 minutes (VMs), and
# requests have their real per-minute cost (data.request_cost). 3 and 5 minutes are kept for testing only.
# The agent sees yesterday and last week: 7 history days, last week's next 10 minutes in the observation.
CALIBRATED = replace(ClusterConfig(), history_days=7, lastweek_window=10, boot_delays=(0, 1, 2, 4, 6))
# The simulators an agent can train on. Every agent is scored with replace(..., history_days=7), on the same days as
# HPA; the 1-day ones read nothing older than yesterday, so Azure gives 9 training days per app instead of 3.
FORECAST_1DAY = replace(CALIBRATED, forecast=True, history_days=1, lastweek_window=0)  # a forecast (env._forecast)
RISE = replace(FORECAST_1DAY, rise=True)  # also the forecast over the current load (env._rise)
VARIANTS = {"rebuild": CALIBRATED, "forecast-1d": FORECAST_1DAY, "rise": RISE,
            "rise-match": replace(RISE, match_window=60)}  # also whether today follows yesterday (env._mismatch)
# Domains, each drawn equally often in training (real_traffic).
DOMAINS = {"azure": ("azure",), "huawei": HUAWEI, "huawei2025": ("huawei2025",)}
HEADROOM_TARGETS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def real_traffic(domains, history_days, cost=False):
    """Each episode is a real training day (with its history days). domains is a list of groups of datasets: an
    episode first picks a group, each with the same chance, then a day from it, so a small group is not drowned out.
    cost: traces carry their real request cost (data.episodes).
    """
    groups = [[trace for _, trace in episodes("train", datasets, history_days, cost)] for datasets in domains]

    def draw(rng):
        real = groups[rng.integers(len(groups))]
        return real[rng.integers(len(real))]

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


def train(late_penalty, seed, steps, n_envs=8, config=CALIBRATED, cost=True, checkpoint=None,
          on_save=None, save_every=250_000, domains=(DOMAINS["azure"], DOMAINS["huawei"])):
    """Train one PPO agent (Stable-Baselines3 defaults) on real training days. late_penalty sets the cost against
    late-requests trade-off.
    domains: groups of datasets to train on, each drawn equally often (real_traffic).
    checkpoint: folder where progress is saved every save_every steps and at the end. If it already holds a save, the
    run continues from it, so a run restarted midway (a Modal preemption) does not start over. A continued run is not
    step-for-step identical to an uninterrupted one (the half-collected batch of experience is lost). on_save runs
    after each save with the steps done so far (a Modal volume commit)."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    torch.set_num_threads(1)  # the network is small; more threads only add overhead
    config = replace(config, late_penalty=late_penalty)
    traffic = real_traffic(domains, config.history_days, cost)
    venv = make_vec_env(lambda: HeadroomEnv(AutoscaleEnv(traffic, config)), n_envs=n_envs, seed=seed)
    saved = Path(checkpoint) if checkpoint else None
    if saved and (saved / "model.zip").exists():
        venv = VecNormalize.load(saved / "vecnormalize.pkl", venv)  # the reward scale learned so far
        model = PPO.load(saved / "model.zip", env=venv, device="cpu")
    else:
        # Observations are already scaled by cluster capacity; only the reward needs scaling.
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True)
        model = PPO("MlpPolicy", venv, seed=seed, verbose=0, device="cpu")
        # start close to HPA: the 70% target half the time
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


def finetune(model, traces, late_penalty, seed, steps, config, n_envs=8):
    """Keep training a trained agent on one app's own earlier days (traces: (requests, request cost) pairs, or a
    function rng -> one such pair), as an operator would before running it on that app. Same PPO settings as the shared run; the reward scale is learned
    again from these days, since the shared run does not save it."""
    import torch
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    torch.set_num_threads(1)
    config = replace(config, late_penalty=late_penalty)
    days = traces if callable(traces) else lambda rng: traces[rng.integers(len(traces))]  # a draw function, or a list
    venv = make_vec_env(lambda: HeadroomEnv(AutoscaleEnv(days, config)), n_envs=n_envs, seed=seed)
    model.set_env(VecNormalize(venv, norm_obs=False, norm_reward=True))
    model.set_random_seed(seed)
    model.learn(total_timesteps=steps)
    return model


def score(make_policy, split, dataset="azure", config=None, cost=False, apps=None):
    """Run a policy on every episode of a split. Returns server-minutes per day and late/dropped %, and per app
    [server-minutes, late, dropped, requests, days], so results can be resampled by app (scripts/evaluate.py).
    cost: traces carry their real request cost (data.episodes). apps: only these apps' episodes."""
    config = config or ClusterConfig()
    traces = [t for t in episodes(split, dataset, config.history_days, cost) if apps is None or app_name(t[0]) in apps]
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

    def act(self, env):
        choice, _ = self.model.predict(env._obs(), deterministic=True)
        return self.headroom.action(env, int(choice))
