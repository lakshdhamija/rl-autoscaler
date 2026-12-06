"""The Kubernetes autoscaler rule (HPA) and an episode runner. A policy reads the env state and returns an action."""

import math
from collections import deque

import numpy as np


def _action(env, desired):
    c = env.config
    total = env.running + len(env.booting)
    return int(np.clip(desired - total, -c.max_step, c.max_step)) + c.max_step


class ThresholdPolicy:
    """The Kubernetes Horizontal Pod Autoscaler rule: desired = ceil(load / (capacity * target)), where load is
    the env's work (requests x request cost), so with real request costs it scales on CPU as in production.

    Keeps the two HPA defaults that change behaviour here: a 10% tolerance band, and a
    5-minute scale-down stabilization window (scale down only to the highest count asked
    for in the last 5 minutes). It reacts to the last observed minute of load.
    """

    def __init__(self, target=0.7, tolerance=0.1, down_window=5):
        self.target, self.tolerance, self.down_window = target, tolerance, down_window

    def reset(self):
        self.recent = deque(maxlen=self.down_window)

    def load_estimate(self, env):
        return env.history[-1]

    def act(self, env):
        total = env.running + len(env.booting)
        raw = self.load_estimate(env) / (env.config.capacity_per_server * self.target)
        desired = total if abs(raw / total - 1) <= self.tolerance else math.ceil(raw)
        self.recent.append(desired)
        if desired < total:
            desired = min(total, max(self.recent))
        return _action(env, desired)


def rollout(env, policy, seed=None):
    """Run one episode and return the info dict of every step, with the reward added."""
    policy.reset()
    env.reset(seed=seed)
    rows, done = [], False
    while not done:
        _, reward, terminated, truncated, info = env.step(policy.act(env))
        rows.append({**info, "reward": reward})
        done = terminated or truncated
    return rows
