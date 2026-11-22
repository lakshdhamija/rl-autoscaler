"""Real traffic, scaled to the simulated cluster.

azure:          busy HTTP apps from the Azure Functions 2019 trace, 14 days (scripts/prepare_azure.py)
huawei-public:  busy functions from the Huawei Public Cloud 2023 trace, 26 days (scripts/prepare_huawei.py)
huawei-private: busy functions from the Huawei Private Cloud 2023 trace, 33 days (scripts/prepare_huawei.py)
"""

import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data"
DATASETS = {"azure": "azure2019_http_apps", "huawei-public": "huawei2023_public", "huawei-private": "huawei2023_private"}
HUAWEI = ("huawei-public", "huawei-private")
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


def episodes(split, dataset="azure", history_days=1):
    """Traces of history_days days of history, then the day the agent acts on, scaled to the cluster.
    dataset is one name or a tuple of names. For Azure with 1 history day:

    train:     training apps, days 2-10
    test_days: training apps, days 11-14 (unseen days)
    test_apps: held-out apps, days 2-14 (unseen apps)
    """
    if not isinstance(dataset, str):
        return [e for d in dataset for e in episodes(split, d, history_days)]
    apps, meta = load(dataset)
    (t0, t1), (s0, s1) = meta["train_days"], meta["test_days"]
    names, days = {"train": (meta["train_apps"], range(t0 + history_days, t1 + 1)),
                   "test_days": (meta["train_apps"], range(s0, s1 + 1)),
                   "test_apps": (meta["test_apps"], range(1 + history_days, s1 + 1))}[split]
    return [(f"{name} day {d}", scale(apps[name], t1)[(d - 1 - history_days) * 1440:d * 1440])
            for name in names for d in days]


def train_series(dataset="azure"):
    """Unscaled training days of every training app, for fitting the synthetic generator."""
    apps, meta = load(dataset)
    return [apps[name][:meta["train_days"][1] * 1440] for name in meta["train_apps"]]
