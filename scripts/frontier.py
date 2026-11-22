"""Cost against late requests: PPO agents against the baselines at several targets.

A policy is better if it has fewer late requests at the same cost, so each method is a curve:
the baselines sweep their target utilization, each PPO kind sweeps its late penalty (mean of 3 seeds, bars = min/max).

  python scripts/frontier.py            Azure batch (results/ppo), two-day traces  -> results/frontier.png
  python scripts/frontier.py --hpa      hpa batch (results/ppo-hpa): Azure and Huawei with 7 history days,
                                        against the Kubernetes rule (HPA) only        -> results/frontier-hpa.png
"""

import argparse
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_autoscaler.data import HUAWEI
from rl_autoscaler.policies import SeasonalPolicy, ThresholdPolicy
from rl_autoscaler.train import WEEKLY, score

AZURE = {"test_days": "Unseen days (days 11-14 of training apps)", "test_apps": "Unseen apps (5 held-out apps)"}
WEEKLY_PANELS = {"azure/test_days": "Azure, unseen days", "azure/test_apps": "Azure, held-out apps",
                 "huawei/test_days": "Huawei, unseen days", "huawei/test_apps": "Huawei, held-out functions"}
RULES = {"Kubernetes rule (HPA)": ThresholdPolicy, "same time yesterday": SeasonalPolicy}


def baseline(job):
    weekly, panel, name, target = job
    if not weekly:
        return job, score(lambda: RULES[name](target=target), panel)
    data, split = panel.split("/")
    return job, score(lambda: RULES[name](target=target), split, "azure" if data == "azure" else HUAWEI, WEEKLY)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hpa", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()
    args.weekly = args.hpa  # the hpa batch uses the multi-week test sets and config (train.WEEKLY)
    panels = WEEKLY_PANELS if args.hpa else AZURE
    rules = list(RULES)[:1] if args.hpa else list(RULES)
    refs = rules[1:] or rules  # the azure batch is compared with "same time yesterday", the hpa batch with HPA
    targets = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9) if args.hpa else (0.4, 0.5, 0.6, 0.7, 0.8)
    folder = "results/ppo-hpa" if args.hpa else "results/ppo"
    out = args.out or ("results/frontier-hpa.png" if args.hpa else "results/frontier.png")

    with Pool() as pool:
        done = dict(pool.map(baseline, [(args.weekly, p, n, t) for p in panels for n in rules for t in targets]))
    ppo = defaultdict(lambda: defaultdict(list))  # kind -> penalty -> runs
    for path in sorted(Path(folder).glob("*.json")):
        r = json.loads(path.read_text())
        ppo[r["kind"] + (", trained with misleading history" if r.get("bad_days") else "")][r["penalty"]].append(r)

    cols = 2
    rows_n = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(12, 4.5 * rows_n), squeeze=False)
    for ax, (panel, title) in zip(axes.flat, panels.items()):
        print(f"\n{title}")
        for name in rules:
            points = [done[(args.weekly, panel, name, t)] for t in targets]
            ax.plot([p["cost_per_day"] for p in points], [p["late_pct"] for p in points], "o-",
                    label=f"{name}, targets {targets[0]:.0%}-{targets[-1]:.0%}")
            for t, p in zip(targets, points):
                print(f"  {name:22} target {t:.0%}   {p['cost_per_day']:8,.0f} server-min/day  {p['late_pct']:5.2f}% late")
        for kind, by_penalty in sorted(ppo.items()):
            label = f"PPO {kind}, {next(iter(by_penalty.values()))[0]['steps'] / 1e6:g}M steps"
            rows = []
            for penalty in sorted(by_penalty):
                cost = np.array([r[panel]["cost_per_day"] for r in by_penalty[penalty]])
                late = np.array([r[panel]["late_pct"] for r in by_penalty[penalty]])
                rows.append((cost.mean(), late.mean(), late.min(), late.max()))
                # each seed against the best rule at that seed's own cost
                ref = [rule_late_at(c, [[done[(args.weekly, panel, n, t)] for t in targets] for n in refs])
                       for c in cost]
                vs = [f"{100 * (l / r - 1):+.0f}%" if r else "n/a" for l, r in zip(late, ref)]
                better = sum(1 for l, r in zip(late, ref) if r and l < r)
                print(f"  {label:22} penalty {penalty:<5} {cost.mean():8,.0f} server-min/day  {late.mean():5.2f}% late"
                      f"  (seeds {late.min():.2f}-{late.max():.2f}, n={len(late)})  vs {'HPA' if refs == rules else 'best rule'} at equal cost: {' '.join(vs)}"
                      f"  [{better}/{len(late)} better]")
            c, m, lo, hi = map(np.array, zip(*rows))
            ax.errorbar(c, m, yerr=[m - lo, hi - m], fmt="s-", capsize=3, label=f"{label}, late penalties (3 seeds)")
        ax.set_title(title)
        ax.set_xlabel("server-minutes per day (cost)")
        ax.set_ylabel("late requests (%)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"\nplot saved to {out}")


if __name__ == "__main__":
    main()
