"""Hyperparameter search for PPO (Optuna, TPE sampler), scored on the validation sets against HPA tuned per app.

Each trial trains one agent (late penalty 0.1, seed 0, both domains drawn equally often, calibrated servers) and
runs it on the validation apps at boot delays 0, 3 and 6. Its score is the agent's mean extra cost over HPA with
a per-app target at the same late penalty (cost = server-minutes + penalty x late requests, the agent's own
reward), averaged over Azure and Huawei and the three boot delays: below 0 means the agent beats it. The search
space follows RL Baselines3 Zoo's PPO sampler (rl_zoo3/hyperparams_opt.py), narrowed to this problem's scale.
The test sets are never used.

  modal run --detach scripts/modal_train.py --tune-trials 48     -> results/tune/ on the Modal volume
"""

from evaluate import hpa_eval, hpa_tune, per_app_choice
from frontier import TARGETS

PENALTY = 0.1
BOOTS = (0, 3, 6)
PANELS = ("azure/val", "huawei/val")  # Huawei 2025 is kept out of tuning: it checks that the tuned settings carry over
ARCHS = {"small": [64, 64], "medium": [256, 256]}


def sample(trial):
    """PPO settings for one trial (the keys are Stable-Baselines3 PPO arguments, plus net_arch)."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True),
        "n_steps": trial.suggest_categorical("n_steps", [256, 512, 1024, 2048]),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
        "n_epochs": trial.suggest_categorical("n_epochs", [5, 10, 20]),
        "gamma": trial.suggest_categorical("gamma", [0.95, 0.98, 0.99, 0.995]),
        "gae_lambda": trial.suggest_categorical("gae_lambda", [0.9, 0.95, 0.98, 1.0]),
        "clip_range": trial.suggest_categorical("clip_range", [0.1, 0.2, 0.3]),
        "ent_coef": trial.suggest_float("ent_coef", 1e-6, 3e-2, log=True),
        "net_arch": ARCHS[trial.suggest_categorical("net_arch", list(ARCHS))],
    }


def reference(pool):
    """HPA's per-app runs on the validation sets: {(panel, boot): (per-target eval sums, per-target tuning sums)}."""
    jobs = [(p, b, t) for p in PANELS for b in BOOTS for t in TARGETS]
    evals, tunes = dict(pool.map(hpa_eval, jobs)), dict(pool.map(hpa_tune, jobs))
    return {(p, b): ({t: evals[(p, b, t)] for t in TARGETS}, {t: tunes[(p, b, t)] for t in TARGETS})
            for p in PANELS for b in BOOTS}


def extra_cost(scores, ref, penalty=PENALTY):
    """Mean % extra cost of the agent over HPA with a per-app target, over the validation panels and boot delays."""
    out = []
    for (panel, boot), (evals, tunes) in ref.items():
        choice = per_app_choice(tunes, penalty)
        hpa = sum(evals[choice[a]][a][0] + penalty * evals[choice[a]][a][1] for a in choice)
        apps = scores[f"{panel}/boot-{boot}"]["apps"]
        agent = sum(v[0] + penalty * v[1] for v in apps.values())
        out.append(100 * (agent / hpa - 1))
    return sum(out) / len(out)
