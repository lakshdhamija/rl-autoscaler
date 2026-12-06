"""Real traffic, scaled to the simulated cluster.

azure:          busy HTTP apps from the Azure Functions 2019 trace, 14 days (scripts/prepare_azure.py)
huawei-public:  busy functions from the Huawei Public Cloud 2023 trace, 26 days (scripts/prepare_huawei.py)
huawei-private: busy functions from the Huawei Private Cloud 2023 trace, 33 days (scripts/prepare_huawei.py)
nasa, clarknet:  test only (NEW_DOMAINS): NASA and ClarkNet web servers, 1995 (scripts/prepare_new_domains.py)
huawei-private-cost: request cost per minute of the huawei-private functions (scripts/prepare_huawei_cost.py)
huawei2025:     busy functions from the Huawei Public time series 2025, regions 1-5, 31 days, with their own
                request cost (huawei2025-cost) (scripts/prepare_huawei2025.py)
"""

import gzip
import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data"
DATASETS = {"azure": "azure2019_http_apps", "huawei-public": "huawei2023_public", "huawei-private": "huawei2023_private",
            "nasa": "nasa1995_http", "clarknet": "clarknet1995_http", "huawei-private-cost": "huawei2023_private_cost",
            "huawei2025": "huawei2025", "huawei2025-cost": "huawei2025_cost"}
OWN_COST = {"huawei-private": "huawei-private-cost", "huawei2025": "huawei2025-cost"}  # traces with their own cost
HUAWEI = ("huawei-public", "huawei-private")
NEW_DOMAINS = ("nasa", "clarknet")  # never trained on
P99_TARGET = 14_700.0  # busiest 1% of minutes need ~35 of 50 servers at 70% utilization; bursts go higher


@lru_cache(maxsize=None)
def load(dataset="azure"):
    """Return ({app id: requests per minute}, metadata with source, license and split)."""
    path = ROOT / DATASETS[dataset]
    with gzip.open(path.with_suffix(".csv.gz"), "rt") as f:
        names = f.readline().strip().split(",")[1:]
        values = np.loadtxt(f, delimiter=",", ndmin=2)[:, 1:]
    return dict(zip(names, values.T)), json.loads(path.with_suffix(".json").read_text())


def scale(series, train_days=10):
    """Scale an app so its busiest 1% of training minutes sits at P99_TARGET. Uses training days only."""
    return series * P99_TARGET / np.percentile(series[:train_days * 1440], 99)


def request_cost(dataset, split, name, start, stop):
    """Real request cost for minutes start:stop of one trace. Huawei Private and 2025 functions have their own; every other
    trace borrows a stretch of one: training and validation traces from the training functions' training days, test
    traces from the held-out functions, so no test cost is trained on or tuned on. The borrowed stretch is fixed per trace (seeded by name)."""
    if dataset in OWN_COST:
        return load(OWN_COST[dataset])[0][name][start:stop]
    costs, meta = load("huawei-private-cost")
    test = split.startswith("test")
    pool = meta["test_apps"] if test else meta["train_apps"]
    rng = np.random.default_rng(zlib.crc32(f"{dataset} {name} {start}".encode()))
    source = costs[pool[rng.integers(len(pool))]]
    end = len(source) if test else 1440 * meta["train_days"][1]
    begin = rng.integers(end - (stop - start) + 1)
    return source[begin:begin + stop - start]


def episodes(split, dataset="azure", history_days=1, cost=False):
    """Traces of history_days days of history, then the day the agent acts on, scaled to the cluster.
    dataset is one name or a tuple of names. For Azure with 1 history day:

    train:     training apps, days 2-10
    val:       validation apps, days 2-10 (unseen apps, training days only): every design choice is made here
    test_days: training apps, days 11-14 (unseen days)
    test_apps: held-out apps, days 2-14 (unseen apps)

    cost: each trace is a pair (requests, real request cost per minute) instead of requests (see request_cost).
    """
    if not isinstance(dataset, str):
        return [e for d in dataset for e in episodes(split, d, history_days, cost)]
    apps, meta = load(dataset)
    (t0, t1), (s0, s1) = meta["train_days"], meta["test_days"]
    names, days = {"train": (meta["train_apps"], range(t0 + history_days, t1 + 1)),
                   "val": (meta.get("val_apps", []), range(t0 + history_days, t1 + 1)),
                   "test_days": (meta["train_apps"], range(s0, s1 + 1)),
                   "test_apps": (meta["test_apps"], range(1 + history_days, s1 + 1))}[split]
    out = []
    for name in names:
        series = scale(apps[name], t1)
        for d in days:
            start, stop = (d - 1 - history_days) * 1440, d * 1440
            trace = series[start:stop]
            out.append((f"{name} day {d}", (trace, request_cost(dataset, split, name, start, stop)) if cost else trace))
    return out

