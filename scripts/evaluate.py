"""Trained agents against HPA at the same cost, with 95% confidence ranges, on the validation sets (default) or,
once at the end, on the test sets.

Two HPA references, each taken at a run's own cost (linear between points, frontier.rule_late_at):
  shared target   one target for every app, 40% to 90%, as in the earlier results
  per-app target  each app gets the target that is best on its own earlier days for a given late penalty, as an
                  operator would tune it; sweeping the penalty gives the curve. An agent that beats the shared
                  target but not this one is only setting HPA's level per app, not timing its spare servers.
Confidence: the apps are resampled with replacement 1,000 times. In each sample every run is compared with HPA
at its cost, and the runs are summarised by their interquartile mean (IQM, the mean of the middle half; Agarwal
et al., Deep Reinforcement Learning at the Edge of the Statistical Precipice, NeurIPS 2021). The range is the
middle 95% of the samples; a range entirely below 0 means fewer late requests than HPA.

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

from frontier import TARGETS, rule_late_at
from rl_autoscaler.data import HUAWEI, load, request_cost, scale
from rl_autoscaler.env import AutoscaleEnv
from rl_autoscaler.policies import ThresholdPolicy, rollout
from rl_autoscaler.train import CALIBRATED, score

DATA = {"azure": ("azure",), "huawei": HUAWEI, "huawei2025": ("huawei2025",)}
VAL_PANELS = ("azure/val", "huawei/val", "huawei2025/val")
TEST_PANELS = ("azure/test_days", "azure/test_apps", "huawei/test_days", "huawei/test_apps",
               "huawei2025/test_days", "huawei2025/test_apps")
PENALTIES = (0.0, *np.geomspace(1e-4, 1e3, 36))  # per-app HPA: late penalties to sweep
SAMPLES = 1000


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
    apps = tune[TARGETS[0]]
    return {a: min(TARGETS, key=lambda t: tune[t][a][0] + penalty * tune[t][a][1]) for a in apps}


def iqm(values):
    v = np.sort(np.asarray(values, dtype=float))
    k = len(v) // 4
    return float(v[k:len(v) - k].mean())


def compare(runs, shared, tuned, apps, rng):
    """IQM over runs of late requests vs HPA at the same cost (%), on all apps and on resampled apps."""
    def arrays(per_app):
        return np.array([per_app[a] for a in apps], dtype=float)  # apps x [cost, late, dropped, requests, days]

    def point(totals):
        return {"cost_per_day": totals[0] / totals[4], "late_pct": 100 * totals[1] / totals[3]}

    run_arr = [arrays(r) for r in runs]
    curves = {"shared": [arrays(shared[t]) for t in TARGETS], "per-app": [arrays(t) for t in tuned]}
    weights = [np.ones(len(apps))] + [np.bincount(rng.integers(len(apps), size=len(apps)), minlength=len(apps))
                                      for _ in range(SAMPLES)]
    out = {}
    for name, curve in curves.items():
        stats, better = [], None
        for w in weights:
            ref = [point(w @ c) for c in curve]
            vs = []
            for r in run_arr:
                p = point(w @ r)
                late = rule_late_at(p["cost_per_day"], [ref])
                if late:  # None: cost outside HPA's range; 0: no late requests to compare with
                    vs.append(100 * (p["late_pct"] / late - 1))
            if better is None:
                better = (int(sum(v < 0 for v in vs)), len(vs))
            stats.append(iqm(vs) if vs else np.nan)
        lo, hi = np.nanpercentile(stats[1:], [2.5, 97.5])
        out[name] = {"iqm_pct": stats[0], "ci95": [float(lo), float(hi)], "runs_better": better[0],
                     "runs_compared": better[1]}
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
                print(f"  {folder.name:22}" + "".join(
                    f" | vs {k} target: {v['iqm_pct']:+5.1f}% [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}],"
                    f" {v['runs_better']}/{v['runs_compared']} runs better" for k, v in res.items()))
    name = "test" if args.test else "val"
    Path(f"results/evaluate-{name}.json").write_text(json.dumps(out, indent=1))
    print(f"\nsaved results/evaluate-{name}.json")


if __name__ == "__main__":
    main()
