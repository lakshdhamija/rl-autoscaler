"""Trained agents against HPA at the same cost, with 95% confidence ranges, on the validation sets (default) or,
once at the end, on the test sets.

HPA runs at every target from 20% to 95% in steps of 1%, so the straight lines between targets
(rule_late_at) barely flatter the agent.

Main score (the pass criteria use it): each app is compared with HPA on that app alone, at the app's own cost; the
median over apps gives one number per run, so a few large apps cannot decide it. An app is skipped when its cost
is outside HPA's range or HPA has no late requests there.
Two pooled scores, all apps added up and compared at a run's total cost, are reported next to it:
  shared target   one target for every app
  per-app target  each app gets the target that is best on its own earlier days for a given late penalty, as an
                  operator would tune it; sweeping the penalty gives the curve. An agent that beats the shared
                  target but not this one is only setting HPA's level per app, not timing its spare servers.
Confidence: the apps and the runs are resampled with replacement 1,000 times, and in each sample the runs are
summarised by their interquartile mean (IQM, the mean of the middle half; Agarwal et al., Deep Reinforcement
Learning at the Edge of the Statistical Precipice, NeurIPS 2021). The range is the middle 95% of the samples; a
range entirely below 0 means fewer late requests than HPA.
Criteria (README, fixed before retraining): pass = main score below 0 with its whole range below 0, at least 80% of
runs better (12 of 15), and no run more than 10% worse (Huawei 2023); not worse = main score at or below 0 and no
run more than 10% worse (Azure, Huawei 2025).

  python scripts/evaluate.py results/ppo-rebuild-all [more folders]       validation sets
  python scripts/evaluate.py --test results/ppo-rebuild-all [...]         test sets, from the *.test.json files
                                                                         (modal_train.py --final); logged in
                                                                         results/test-log.tsv
"""

import argparse
import json
import subprocess
from dataclasses import replace
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from rl_autoscaler.data import HUAWEI, load, request_cost, scale
from rl_autoscaler.env import AutoscaleEnv
from rl_autoscaler.policies import ThresholdPolicy, rollout
from rl_autoscaler.train import CALIBRATED, score

DATA = {"azure": ("azure",), "huawei": HUAWEI, "huawei2025": ("huawei2025",)}
VAL_PANELS = ("azure/val", "huawei/val", "huawei2025/val")
TEST_PANELS = ("azure/test_days", "azure/test_apps", "huawei/test_days", "huawei/test_apps",
               "huawei2025/test_days", "huawei2025/test_apps")
TARGETS = tuple(round(0.2 + 0.01 * i, 2) for i in range(76))  # HPA's targets, 20% to 95%
PENALTIES = (0.0, *np.geomspace(1e-4, 1e3, 36))  # per-app HPA: late penalties to sweep
SAMPLES = 1000


def rule_late_at(cost, curves):
    """Late % of the best rule at this cost: the lower envelope of the rules' cost-late curves (linear between
    targets). None when the cost is outside every curve's range."""
    best = None
    for points in curves:
        pts = sorted((p["cost_per_day"], p["late_pct"]) for p in points)
        for (c0, l0), (c1, l1) in zip(pts, pts[1:]):
            if c0 <= cost <= c1:
                late = l0 + (l1 - l0) * (cost - c0) / (c1 - c0)
                best = late if best is None else min(best, late)
    return best


def config(boot):
    return replace(CALIBRATED, boot_delays=(boot,))


def hpa_eval(job):
    """HPA at one target on every episode of a panel: per app [cost, late, dropped, requests, days]."""
    panel, boot, target = job
    data, split = panel.split("/")
    return job, score(lambda: ThresholdPolicy(target=target), split, DATA[data], config(boot), cost=True)["apps"]


def hpa_tune(job):
    """HPA at one target on each app's days before the ones it is scored on (its own past, as an operator would
    tune it): per app (cost, late). Unseen days are scored from their first day; the other splits from day 8,
    after the 7 history days."""
    panel, boot, target = job
    data, split = panel.split("/")
    c = replace(config(boot), yesterday_window=0, lastweek_window=0)  # HPA reads no history: act on every minute
    out = {}
    for dataset in DATA[data]:
        apps, meta = load(dataset)
        names = meta["train_apps"] if split == "test_days" else meta["val_apps" if split == "val" else "test_apps"]
        first = meta["test_days"][0] if split == "test_days" else 1 + c.history_days
        for name in names:
            stop = (first - 1) * 1440
            trace = (scale(apps[name], meta["train_days"][1])[:stop], request_cost(dataset, split, name, 0, stop))
            rows = rollout(AutoscaleEnv(trace, c), ThresholdPolicy(target=target))
            out[name] = (sum(r["cost"] for r in rows), sum(r["late"] for r in rows))
    return job, out


def per_app_choice(tune, penalty):
    """For each app, the target with the lowest cost + penalty x late on its own earlier days."""
    targets = sorted(tune)
    return {a: min(targets, key=lambda t: tune[t][a][0] + penalty * tune[t][a][1]) for a in tune[targets[0]]}


def iqm(values):
    v = np.sort(np.asarray(values, dtype=float))
    v = v[~np.isnan(v)]
    k = len(v) // 4
    return float(v[k:len(v) - k].mean()) if len(v) else np.nan


def point(totals):
    """[cost, late, dropped, requests, days] -> cost per day and late %."""
    return {"cost_per_day": totals[0] / totals[4], "late_pct": 100 * totals[1] / totals[3]}


def change(p, curve):
    """Late % of point p vs HPA's curve at p's cost (%); NaN when the cost is outside the curve or HPA has no late
    requests there."""
    late = rule_late_at(p["cost_per_day"], [curve])
    return 100 * (p["late_pct"] / late - 1) if late else np.nan


def summary(table, rng):
    """table: runs x samples of per-run scores, column 0 on all apps. IQM over runs, and its 95% range over samples
    that also resample the runs."""
    runs = len(table)
    stats = [iqm(table[rng.integers(runs, size=runs), s]) for s in range(1, table.shape[1])]
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    full = table[:, 0]
    return {"iqm_pct": iqm(full), "ci95": [float(lo), float(hi)], "runs_better": int((full < 0).sum()),
            "runs_compared": int((~np.isnan(full)).sum()), "worst_run_pct": float(np.nanmax(full)) if (~np.isnan(full)).any() else np.nan,
            "per_run": [float(x) for x in full]}


def compare(runs, shared, tuned, apps, rng):
    """Late requests vs HPA at the same cost (%): the main per-app score and the two pooled scores."""
    def arrays(per_app):
        return np.array([per_app[a] for a in apps], dtype=float)  # apps x [cost, late, dropped, requests, days]

    run_arr = [arrays(r) for r in runs]
    picks = [np.arange(len(apps))] + [rng.integers(len(apps), size=len(apps)) for _ in range(SAMPLES)]
    curves = {"shared": [arrays(shared[t]) for t in sorted(shared)], "per-app": [arrays(t) for t in tuned]}

    # main: runs x apps, each app against HPA on that app alone; a sample's score per run is the median over its apps
    per_app = np.array([[change(point(r[i]), [point(c[i]) for c in curves["shared"]]) for i in range(len(apps))]
                        for r in run_arr])
    with np.errstate(all="ignore"):  # a run whose sampled apps are all skipped gives NaN, which iqm drops
        main = np.array([[np.nanmedian(row[p]) if not np.isnan(row[p]).all() else np.nan for p in picks]
                         for row in per_app])
    out = {"main": summary(main, rng) | {"apps_skipped": int(np.isnan(per_app).sum()), "apps_compared": per_app.size}}
    m = out["main"]
    m["not_worse"] = bool(m["iqm_pct"] <= 0 and m["worst_run_pct"] <= 10)  # Azure and Huawei 2025 (README)
    m["passes"] = bool(m["not_worse"] and m["iqm_pct"] < 0 and m["ci95"][1] < 0 and m["runs_better"] >= 0.8 * len(runs))

    # pooled: all sampled apps added up, compared at the run's total cost
    for name, curve in curves.items():
        weights = [np.bincount(p, minlength=len(apps)) for p in picks]
        pooled = np.array([[change(point(w @ r), [point(w @ c) for c in curve]) for w in weights] for r in run_arr])
        out[f"pooled {name}"] = summary(pooled, rng)
    return out


def load_runs(folder, test):
    """Each run's scores: validation from {name}.json plus {name}.more.json (scored later), or test from {name}.test.json."""
    out = []
    for path in sorted(folder.glob("*.test.json" if test else "*.json")):
        if test or not path.name.endswith((".more.json", ".test.json")):  # names hold dots (penalty-0.1)
            run = json.loads(path.read_text())
            more = path.with_suffix(".more.json")
            if not test and more.exists():
                run.update(json.loads(more.read_text()))
            out.append(run)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--test", action="store_true", help="the test sets: run once, at the end")
    args = parser.parse_args()
    panels = TEST_PANELS if args.test else VAL_PANELS
    runs = {f: load_runs(f, args.test) for f in args.folders}
    if not all(runs.values()):
        raise SystemExit("no results in " + ", ".join(str(f) for f, r in runs.items() if not r))
    # a panel is compared only where every run was scored on it (modal_train.py --score adds panels later)
    panels = [p for p in panels if all(any(k.startswith(p + "/") for k in r) for g in runs.values() for r in g)]
    if args.test:
        rev = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
        with open("results/test-log.tsv", "a") as log:
            log.write(f"{date.today()}\t{rev}\t{' '.join(map(str, args.folders))}\n")

    first = next(iter(runs.values()))[0]
    boots = sorted({int(k.rsplit("-", 1)[1]) for k in first if "/boot-" in k})  # the boot delays the runs were scored at
    jobs = [(p, b, t) for p in panels for b in boots for t in TARGETS]
    with Pool() as pool:
        evals, tunes = dict(pool.map(hpa_eval, jobs)), dict(pool.map(hpa_tune, jobs))
    rng = np.random.default_rng(0)
    out = {}
    for panel in panels:
        for b in boots:
            shared = {t: evals[(panel, b, t)] for t in TARGETS}
            tune = {t: tunes[(panel, b, t)] for t in TARGETS}
            tuned = []
            for penalty in PENALTIES:
                choice = per_app_choice(tune, penalty)
                tuned.append({a: shared[choice[a]][a] for a in choice})
            apps = sorted(shared[TARGETS[0]])
            print(f"\n{panel}, boot {b} min ({len(apps)} apps): IQM of late requests vs HPA at the same cost, 95% range")
            for folder, group in runs.items():
                key = f"{panel}/boot-{b}"
                res = compare([r[key]["apps"] for r in group], shared, tuned, apps, rng)
                out[f"{folder.name}/{key}"] = res
                m = res["main"]
                print(f"  {folder.name:22} main {m['iqm_pct']:+5.1f}% [{m['ci95'][0]:+.1f}, {m['ci95'][1]:+.1f}],"
                      f" {m['runs_better']}/{m['runs_compared']} runs better, worst {m['worst_run_pct']:+.1f}%,"
                      f" {m['apps_skipped']}/{m['apps_compared']} app scores skipped -> {'PASS' if m['passes'] else 'not worse' if m['not_worse'] else 'fail'}")
                print(f"  {'':22}" + "".join(
                    f" | {k}: {v['iqm_pct']:+5.1f}% [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}],"
                    f" {v['runs_better']}/{v['runs_compared']}" for k, v in res.items() if k != "main"))
    # one file per set of folders, so scoring other folders does not overwrite these results
    path = Path(f"results/evaluate-{'test' if args.test else 'val'}-{'+'.join(f.name for f in args.folders)}.json")
    path.write_text(json.dumps(out, indent=1))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
