import sys
from pathlib import Path

import numpy as np

from rl_autoscaler.data import episodes, load
from rl_autoscaler.policies import ThresholdPolicy
from rl_autoscaler.train import WEEKLY, score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate import iqm, per_app_choice  # noqa: E402


def test_validation_apps_are_apart_and_use_training_days_only():
    for dataset in ("azure", "huawei-public", "huawei-private", "huawei2025"):
        _, meta = load(dataset)
        train, val, test = set(meta["train_apps"]), set(meta["val_apps"]), set(meta["test_apps"])
        assert val and not (val & train) and not (val & test) and not (train & test)
        last = max(int(name.rsplit(" day ", 1)[1]) for name, _ in episodes("val", dataset, 7))
        assert last == meta["train_days"][1]  # never a test day


def test_per_app_scores_add_up_to_the_totals():
    s = score(lambda: ThresholdPolicy(target=0.7), "val", "azure", WEEKLY)
    cost, late, dropped, load_, days = (sum(x) for x in zip(*s["apps"].values()))
    assert np.isclose(cost / days, s["cost_per_day"]) and np.isclose(100 * late / load_, s["late_pct"])


def test_per_app_hpa_picks_the_cheap_target_when_late_is_free_and_spare_servers_when_it_is_dear():
    # cost falls and late rises as the target goes up
    tune = {t: {"a": (1000 * (1 - t), 100 * t), "b": (2000 * (1 - t), 10 * t)} for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}
    assert per_app_choice(tune, 0.0) == {"a": 0.9, "b": 0.9}
    assert per_app_choice(tune, 1e6) == {"a": 0.4, "b": 0.4}
    assert per_app_choice(tune, 20.0) == {"a": 0.4, "b": 0.9}  # the same penalty, a different target per app


def test_iqm_is_the_mean_of_the_middle_half():
    assert iqm([100, 1, 2, 3, 4, 5, 6, -100]) == 3.5


def test_tuning_score_is_zero_when_the_agent_matches_per_app_hpa():
    from tune import extra_cost

    evals = {t: {"a": [100.0 * t, 10.0, 0.0, 1000.0, 1], "b": [50.0, 5.0 * t, 0.0, 500.0, 1]} for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}
    tunes = {t: {"a": (100.0 * t, 10.0), "b": (50.0, 5.0 * t)} for t in evals}
    ref = {("azure/val", 3): (evals, tunes)}
    picked = per_app_choice(tunes, 0.1)
    scores = {"azure/val/boot-3": {"apps": {a: evals[picked[a]][a] for a in picked}}}
    assert abs(extra_cost(scores, ref)) < 1e-9


def test_huawei2025_traces_carry_their_own_request_cost():
    from rl_autoscaler.data import request_cost

    costs, _ = load("huawei2025-cost")
    name, (requests, cost) = episodes("val", "huawei2025", 7, cost=True)[0]
    app = name.rsplit(" day ", 1)[0]
    day = int(name.rsplit(" day ", 1)[1])
    assert np.array_equal(cost, costs[app][(day - 8) * 1440:day * 1440])
    assert np.array_equal(cost, request_cost("huawei2025", "val", app, (day - 8) * 1440, day * 1440))
