"""Build a 31-day dataset from the Huawei Public time series 2025 (Joosen et al., Serverless Cold Starts and Where to
Find Them, EuroSys 2025), with each function's real request cost.

Download the region files ("Region N quantiles") from https://github.com/sir-lab/data-release
(README_data_release_2025.md) and extract their requests/ and totalCost_avg/ folders into
data/raw/huawei2025/timeseries/RN/RN/. Then:
  python scripts/prepare_huawei2025.py   -> data/huawei2025.* and data/huawei2025_cost.*

Functions are picked by the rule in prepare_huawei.py, on the training days only, over all regions together; ids
are "r{region}-{function}-{user}-{pool}", so a region can be kept out later. Request cost per minute is the
function's mean run time (totalCost_avg) over its median on the training days, capped at 0.2x to 5x, as in
prepare_huawei_cost.py.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_huawei import TEST_DAYS, TEST_SHARE, VAL_SHARE, select
from prepare_huawei_cost import CAP

RAW = Path("data/raw/huawei2025/timeseries")
DAYS = 31


def read(region, metric):
    folder = RAW / f"R{region}/R{region}/{metric}"
    if not folder.exists():
        return None
    frames = [pd.read_csv(folder / f"day_{d:02d}.csv").drop(columns=["day", "time"]) for d in range(DAYS)]
    return pd.concat(frames, ignore_index=True)  # minutes x functions; a function missing on a day is NaN there


def main():
    requests, costs = [], []
    for region in range(1, 6):
        x = read(region, "requests")
        if x is None:
            continue
        x = x.fillna(0.0)
        assert len(x) == DAYS * 1440, (region, len(x))
        chosen = [x.columns[i] for i in select(x.to_numpy(float).T)]
        delay = read(region, "totalCost_avg").reindex(columns=chosen)
        typical = delay.iloc[:1440 * (DAYS - TEST_DAYS)].median()
        cost = (delay / typical).clip(1 / CAP, CAP).fillna(1.0)
        names = [f"r{region}-" + c.replace("---", "-") for c in chosen]
        requests.append(x[chosen].set_axis(names, axis=1))
        costs.append(cost.set_axis(names, axis=1))
        print(f"region {region}: {len(chosen)} of {x.shape[1]} functions")
    apps, cost = pd.concat(requests, axis=1), pd.concat(costs, axis=1)
    test = sorted(np.random.default_rng(0).choice(apps.columns, round(TEST_SHARE * apps.shape[1]), replace=False))
    rest = sorted(set(apps.columns) - set(test))
    val = sorted(np.random.default_rng(1).choice(rest, round(VAL_SHARE * len(rest)), replace=False))
    split = {"train_apps": sorted(set(rest) - set(val)), "val_apps": val, "test_apps": test,
             "train_days": [1, DAYS - TEST_DAYS], "test_days": [DAYS - TEST_DAYS + 1, DAYS]}
    common = {"source": "Huawei Public time series 2025, https://github.com/sir-lab/data-release",
              "license": "CC BY 4.0",
              "citation": "Joosen et al., Serverless Cold Starts and Where to Find Them, ACM EuroSys 2025"}
    apps.rename_axis("minute").to_csv("data/huawei2025.csv.gz", float_format="%.0f")
    Path("data/huawei2025.json").write_text(json.dumps({**common,
        "content": f"Requests per minute per function, {DAYS} days, Huawei Public Cloud regions 1-5 (ids start with the "
                   "region), minute 0 = day 1 00:00",
        "selection": "as data/huawei2023_private.json, measured on the training days only, over all regions together",
        **split}, indent=2) + "\n")
    capped = float(((cost >= CAP) | (cost <= 1 / CAP)).to_numpy().mean())
    cost.rename_axis("minute").to_csv("data/huawei2025_cost.csv.gz", float_format="%.3f")
    Path("data/huawei2025_cost.json").write_text(json.dumps({**common,
        "content": "Request cost per minute per function (1 = the function's median run time on the training days), "
                   "from totalCost_avg, the same days and functions as huawei2025",
        "rule": f"run time / median run time on training days, capped to {1 / CAP:g}-{CAP:g}; {100 * capped:.2f}% of "
                "minutes capped; minutes with no run time recorded are 1", **split}, indent=2) + "\n")
    print(f"{apps.shape[1]} functions ({len(split['train_apps'])} train, {len(val)} validation, {len(test)} test), "
          f"{DAYS} days; {100 * capped:.2f}% of cost minutes capped -> data/huawei2025.csv.gz")


if __name__ == "__main__":
    main()
