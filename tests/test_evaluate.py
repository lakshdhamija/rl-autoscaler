import sys
from pathlib import Path

import numpy as np

from rl_autoscaler.data import episodes, load
from rl_autoscaler.policies import ThresholdPolicy
from rl_autoscaler.train import CALIBRATED, score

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
    s = score(lambda: ThresholdPolicy(target=0.7), "val", "azure", CALIBRATED, cost=True)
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


def test_huawei2025_traces_carry_their_own_request_cost():
    from rl_autoscaler.data import request_cost

    costs, _ = load("huawei2025-cost")
    name, (requests, cost) = episodes("val", "huawei2025", 7, cost=True)[0]
    app = name.rsplit(" day ", 1)[0]
    day = int(name.rsplit(" day ", 1)[1])
    assert np.array_equal(cost, costs[app][(day - 8) * 1440:day * 1440])
    assert np.array_equal(cost, request_cost("huawei2025", "val", app, (day - 8) * 1440, day * 1440))


def test_main_score_compares_each_app_with_hpa_at_its_own_cost_and_takes_the_median():
    from evaluate import compare

    # HPA on each app: cost falls and late rises as the target goes up; app "b" is 100x bigger than "a"
    shared = {t: {"a": [1000 * (1 - t), 10 * t, 0, 1000, 1], "b": [1e5 * (1 - t), 1000 * t, 0, 1e5, 1]}
              for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}
    same = {a: shared[0.6][a] for a in "ab"}  # HPA's own point: no change
    half = {"a": [400, 3, 0, 1000, 1], "b": [4e4, 300, 0, 1e5, 1]}  # same cost as target 0.6, half the late requests
    res = compare([same, half, half, half], shared, [], ["a", "b"], np.random.default_rng(0))
    assert res["main"]["runs_better"] == 3 and abs(res["main"]["worst_run_pct"]) < 1e-9
    assert abs(res["main"]["iqm_pct"] - (-50)) < 1e-9  # IQM of [0, -50, -50, -50] drops one value at each end
    assert res["main"]["apps_skipped"] == 0


def test_pass_needs_the_whole_range_below_zero_and_no_run_much_worse():
    from evaluate import compare

    shared = {t: {"a": [1000 * (1 - t), 10 * t, 0, 1000, 1]} for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}
    better = {"a": [400, 3, 0, 1000, 1]}  # -50%
    worse = {"a": [400, 9, 0, 1000, 1]}  # +50%
    rng = np.random.default_rng(0)
    assert compare([better] * 15, shared, [], ["a"], rng)["main"]["passes"]
    res = compare([better] * 14 + [worse], shared, [], ["a"], rng)["main"]  # one run 50% worse
    assert not res["passes"] and not res["not_worse"]
