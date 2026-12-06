"""Build multi-week real-traffic datasets from the Huawei Cloud 2023 traces (Joosen et al., SoCC 2023).

Download the two request traces from https://github.com/sir-lab/data-release (README_data_release_2023.md):
  Huawei Public, requests per minute (public_dataset.zip, 9.7 MB): 26 days, 5,093 functions
  Huawei Private, requests per minute (requests_minute.zip, 40.2 MB): 200 functions, 141 days with gaps
and unzip them into data/raw/huawei2023/public and data/raw/huawei2023/private.

Usage: python scripts/prepare_huawei.py [--raw data/raw/huawei2023]

Writes data/huawei2023_public.* (26 days) and data/huawei2023_private.* (its longest run of
consecutive days, 33), each a requests-per-minute table and a metadata file, as for Azure.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = {
    "public": ("public/public_dataset/csv_files/requests_minute", "Huawei Public Cloud: one availability zone"),
    "private": ("private/requests_minute", "Huawei Private Cloud: all availability zones"),
}
TEST_SHARE = 0.3  # share of functions held out for testing
VAL_SHARE = 0.25  # share of the remaining functions held out for validation: every design choice is made on it, never on the test sets
TEST_DAYS = 7     # the last 7 days are the unseen days of the training functions
FLOOR = 100       # requests per minute; below it, counting noise is much of the minute-to-minute change


def longest_run(raw):
    """The longest run of consecutive day files, as {day number: path}."""
    files = {int(re.search(r"day_(\d+)", f.name).group(1)): f for f in raw.glob("day_*.csv")}
    best, run = [], []
    for d in sorted(files):
        run = run + [d] if run and d == run[-1] + 1 else [d]
        best = run if len(run) > len(best) else best
    return {d: files[d] for d in best}


def select(x):
    """The Azure rule: busy functions with traffic every day that vary; near-duplicates removed.
    Every check reads the training days only, so the unseen days play no part in choosing the functions."""
    days = x.shape[1] // 1440 - TEST_DAYS
    x = x[:, :days * 1440]
    mean = x.mean(1)
    keep = ((x.reshape(len(x), days, 1440).sum(2) > 0).all(1)
            & (mean >= FLOOR)
            & (x.std(1) / np.maximum(mean, 1e-9) >= 0.15)
            & ((x == 0).mean(1) < 0.05))
    # Steady enough to serve: no day far above or below the function's typical day. This drops load
    # tests and outages (one function has days at 200x its normal load, beyond any 50-server cluster).
    p99 = np.percentile(x.reshape(len(x), days, 1440), 99, axis=2)
    ratio = p99 / np.maximum(np.median(p99, axis=1, keepdims=True), 1e-9)
    keep &= (ratio.max(1) <= 5) & (ratio.min(1) >= 0.05)
    idx = np.flatnonzero(keep)
    corr = np.corrcoef(x[idx])
    return [int(idx[i]) for i in range(len(idx)) if not any(corr[i, j] > 0.95 for j in range(i))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/huawei2023", type=Path)
    args = parser.parse_args()

    for name, (sub, where) in SOURCES.items():
        run = longest_run(args.raw / sub)
        frames = [pd.read_csv(f) for f in run.values()]
        x = np.nan_to_num(np.concatenate([f.iloc[:, 2:].to_numpy(float) for f in frames])).T  # functions x minutes
        ids = frames[0].columns[2:]
        chosen = select(x)
        apps = pd.DataFrame(x[chosen], index=[f"{name[:3]}-{ids[i]}" for i in chosen])
        days = len(run)
        test = sorted(np.random.default_rng(0).choice(apps.index, round(TEST_SHARE * len(apps)), replace=False))
        rest = sorted(set(apps.index) - set(test))
        val = sorted(np.random.default_rng(1).choice(rest, round(VAL_SHARE * len(rest)), replace=False))
        out = Path(f"data/huawei2023_{name}")
        apps.T.rename_axis("minute").to_csv(out.with_suffix(".csv.gz"), float_format="%.0f")
        meta = {
            "source": "Huawei Cloud traces 2023, https://github.com/sir-lab/data-release",
            "license": "CC BY 4.0",
            "citation": "Joosen et al., How Does It Function? Characterizing Long-term Trends in Production "
                        "Serverless Workloads, ACM SoCC 2023",
            "content": f"Requests per minute per function, {days} consecutive days (trace days {min(run)}-{max(run)}), "
                       f"{where}, minute 0 = day 1 00:00",
            "selection": f"measured on the training days only: traffic on every one, mean >= {FLOOR} requests/minute, "
                         "coefficient of variation >= 0.15, < 5% zero minutes, every day's 99th percentile within "
                         "0.05x-5x of the function's median day, "
                         "near-duplicate functions (correlation > 0.95) removed",
            "train_apps": sorted(set(rest) - set(val)),
            "val_apps": val,
            "test_apps": test,
            "train_days": [1, days - TEST_DAYS],
            "test_days": [days - TEST_DAYS + 1, days],
        }
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{name}: {len(apps)} functions ({len(meta['train_apps'])} train, {len(val)} validation, {len(test)} test), {days} days -> {out}.csv.gz")


if __name__ == "__main__":
    main()
