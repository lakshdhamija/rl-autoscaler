"""Build the processed real-traffic dataset from the Azure Functions 2019 trace.

Download and extract the trace into data/raw/azure2019 first (about 143 MB compressed, 2 GB extracted):
  https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz

Usage: python scripts/prepare_azure.py [--raw data/raw/azure2019]

Writes data/azure2019_http_apps.csv.gz (requests per minute for each selected app, 14 days)
and data/azure2019_http_apps.json (source, license, selection rule, train/test split).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MINUTES = [str(i) for i in range(1, 1441)]
DAYS = 14
TRAIN_DAYS = 10  # days 11-14 are the unseen days
TEST_SHARE = 0.3  # share of apps held out for testing
VAL_SHARE = 0.25  # share of the remaining apps held out for validation: every design choice is made on it, never on the test sets
FLOOR = 100  # requests per minute; below it, counting noise is much of the minute-to-minute change


def http_apps(raw):
    """Sum invocations of HTTP-triggered functions per app, for every minute of the 14 days."""
    per_day = []
    for day in range(1, DAYS + 1):
        df = pd.read_csv(raw / f"invocations_per_function_md.anon.d{day:02d}.csv", dtype={m: "int32" for m in MINUTES})
        per_day.append(df[df.Trigger == "http"].groupby("HashApp")[MINUTES].sum())
    apps = sorted(set().union(*(set(d.index) for d in per_day)))
    series = pd.DataFrame(0.0, index=apps, columns=range(DAYS * 1440))
    for day, d in enumerate(per_day):  # an app missing from a day's file had no requests that day
        series.loc[d.index, day * 1440:(day + 1) * 1440 - 1] = d.to_numpy()
    return series


def select(series):
    """Keep busy apps that serve traffic every day and actually vary; drop near-duplicate apps.
    Every check reads the training days only, so the unseen days play no part in choosing the apps."""
    x = series.to_numpy()[:, :TRAIN_DAYS * 1440]
    mean = x.mean(1)
    keep = ((x.reshape(len(x), TRAIN_DAYS, 1440).sum(2) > 0).all(1)  # traffic on every training day
            & (mean >= FLOOR)                                        # busy enough
            & (x.std(1) / np.maximum(mean, 1e-9) >= 0.15)            # not flat: nothing to autoscale
            & ((x == 0).mean(1) < 0.05))                             # not an on/off batch job
    chosen = series[keep]
    # Some owners run copies of one app; a copy would leak training traffic into the test set.
    corr = np.corrcoef(chosen.to_numpy()[:, :TRAIN_DAYS * 1440])
    unique = [i for i in range(len(chosen)) if not any(corr[i, j] > 0.95 for j in range(i))]
    return chosen.iloc[unique]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/azure2019", type=Path)
    parser.add_argument("--out", default="data/azure2019_http_apps", type=Path)
    args = parser.parse_args()

    apps = select(http_apps(args.raw))
    apps.index = [a[:8] for a in apps.index]  # short ids; the full hashes are anonymous anyway
    assert apps.index.is_unique
    test = sorted(np.random.default_rng(0).choice(apps.index, round(TEST_SHARE * len(apps)), replace=False))
    rest = sorted(set(apps.index) - set(test))
    val = sorted(np.random.default_rng(1).choice(rest, round(VAL_SHARE * len(rest)), replace=False))
    train = sorted(set(rest) - set(val))

    apps.T.rename_axis("minute").to_csv(args.out.with_suffix(".csv.gz"), float_format="%.0f")
    meta = {
        "source": "Azure Functions Trace 2019, https://github.com/Azure/AzurePublicDataset",
        "license": "CC-BY 4.0",
        "citation": "Shahrad et al., Serverless in the Wild: Characterizing and Optimizing the Serverless "
                    "Workload at a Large Cloud Provider, USENIX ATC 2020",
        "content": "Requests per minute per app (sum of its HTTP-triggered functions), 14 days, minute 0 = day 1 00:00",
        "selection": f"measured on the training days only: HTTP traffic on every one, mean >= {FLOOR} requests/minute, "
                     "coefficient of variation >= 0.15, < 5% zero minutes, near-duplicate apps (correlation > 0.95) removed",
        "train_apps": train,
        "val_apps": val,
        "test_apps": test,
        "train_days": [1, TRAIN_DAYS],
        "test_days": [TRAIN_DAYS + 1, DAYS],
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{len(apps)} apps: {len(train)} train, {len(val)} validation, {len(test)} test -> {args.out}.csv.gz")


if __name__ == "__main__":
    main()
