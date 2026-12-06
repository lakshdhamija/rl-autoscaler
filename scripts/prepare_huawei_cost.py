"""Per-minute request cost for the Huawei Private functions (scripts/prepare_huawei.py), from their real run times.

A request's cost in a minute = the function's mean run time in that minute / its median run time over the training
days, so 1 is a typical request and 2 is a request that keeps a server busy twice as long. Huawei records the run
time of each function every minute ("function delay", averaged over its pods). Minutes more than 5x from typical
either way are capped at 5x (0.2 to 5), the bound the steadiness rule in prepare_huawei.py puts on a day's load.

Download function_delay_minute.zip (58 MB) from https://github.com/sir-lab/data-release (README_data_release_2023.md),
unzip it into data/raw/huawei2023/private-metrics, run scripts/prepare_huawei.py first, then:
  python scripts/prepare_huawei_cost.py   -> data/huawei2023_private_cost.csv.gz and .json
"""

import json
from pathlib import Path

import pandas as pd

from prepare_huawei import longest_run

RAW = Path("data/raw/huawei2023")
CAP = 5.0


def main():
    meta = json.loads(Path("data/huawei2023_private.json").read_text())
    apps = meta["train_apps"] + meta["val_apps"] + meta["test_apps"]
    days = sorted(longest_run(RAW / "private/requests_minute"))  # the same 33 days as the request trace
    delay = pd.concat([pd.read_csv(RAW / f"private-metrics/function_delay_minute/day_{d:03d}.csv",
                                   usecols=[a.split("-", 1)[1] for a in apps]) for d in days], ignore_index=True)
    assert len(delay) == 1440 * len(days), len(delay)
    typical = delay.iloc[:1440 * meta["train_days"][1]].median()  # training days only
    cost = (delay / typical).fillna(1.0)
    capped = float(((cost > CAP) | (cost < 1 / CAP)).to_numpy().mean())
    cost = cost.clip(1 / CAP, CAP)
    cost.columns = apps
    out = Path("data/huawei2023_private_cost")
    cost.rename_axis("minute").to_csv(out.with_suffix(".csv.gz"), float_format="%.3f")
    out.with_suffix(".json").write_text(json.dumps({
        **{k: meta[k] for k in ("source", "license", "citation", "train_apps", "val_apps", "test_apps", "train_days", "test_days")},
        "content": f"Request cost per minute per function (1 = the function's median run time on the training days), "
                   f"from Huawei Private function delay per minute, the same {len(days)} days as huawei2023_private",
        "rule": f"run time / median run time on training days, capped to {1 / CAP:g}-{CAP:g}; "
                f"{100 * capped:.2f}% of minutes capped; minutes with no run time recorded are 1",
    }, indent=2) + "\n")
    print(f"{len(apps)} functions, {len(days)} days, {100 * capped:.2f}% of minutes capped -> {out}.csv.gz")


if __name__ == "__main__":
    main()
