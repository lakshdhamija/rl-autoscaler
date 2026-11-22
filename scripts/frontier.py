"""Cost against late requests: the PPO agents against the Kubernetes rule (HPA) at targets from 40% to 90%.

A policy is better if it has fewer late requests at the same cost, so each method is a curve: HPA sweeps its
target utilization, each agent sweeps its late penalty (mean of 3 seeds, bars = min/max). Each run is also
compared with HPA at that run's own cost (linear between HPA's targets).

  python scripts/frontier.py   results in results/ppo-hpa -> results/frontier-hpa.png
"""

import argparse
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_autoscaler.data import HUAWEI
from rl_autoscaler.policies import ThresholdPolicy
from rl_autoscaler.train import WEEKLY, score

PANELS = {"azure/test_days": "Azure, unseen days", "azure/test_apps": "Azure, held-out apps",
          "huawei/test_days": "Huawei, unseen days", "huawei/test_apps": "Huawei, held-out functions"}
TARGETS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def baseline(job):
    panel, target = job
    data, split = panel.split("/")
    return job, score(lambda: ThresholdPolicy(target=target), split, "azure" if data == "azure" else HUAWEI, WEEKLY)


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
    parser.add_argument("--out", default="results/frontier-hpa.png")
    args = parser.parse_args()

    with Pool() as pool:
        done = dict(pool.map(baseline, [(p, t) for p in PANELS for t in TARGETS]))
    ppo = defaultdict(lambda: defaultdict(list))  # agent -> penalty -> runs
    for path in sorted(Path("results/ppo-hpa").glob("*.json")):
        r = json.loads(path.read_text())
        ppo["PPO" + (", trained with misleading history" if r.get("bad_days") else "")][r["penalty"]].append(r)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), squeeze=False)
    for ax, (panel, title) in zip(axes.flat, PANELS.items()):
        print(f"\n{title}")
        hpa = [done[(panel, t)] for t in TARGETS]
        ax.plot([p["cost_per_day"] for p in hpa], [p["late_pct"] for p in hpa], "o-",
                label=f"Kubernetes rule (HPA), targets {TARGETS[0]:.0%}-{TARGETS[-1]:.0%}")
        for t, p in zip(TARGETS, hpa):
            print(f"  HPA target {t:.0%}   {p['cost_per_day']:8,.0f} server-min/day  {p['late_pct']:5.2f}% late")
        for name, by_penalty in sorted(ppo.items()):
            label = f"{name}, {next(iter(by_penalty.values()))[0]['steps'] / 1e6:g}M steps"
            rows = []
            for penalty in sorted(by_penalty):
                cost = np.array([r[panel]["cost_per_day"] for r in by_penalty[penalty]])
                late = np.array([r[panel]["late_pct"] for r in by_penalty[penalty]])
                rows.append((cost.mean(), late.mean(), late.min(), late.max()))
                ref = [rule_late_at(c, [hpa]) for c in cost]  # each seed against HPA at its own cost
                vs = [f"{100 * (l / r - 1):+.0f}%" if r else "n/a" for l, r in zip(late, ref)]
                better = sum(1 for l, r in zip(late, ref) if r and l < r)
                print(f"  {label:22} penalty {penalty:<5} {cost.mean():8,.0f} server-min/day  {late.mean():5.2f}% late"
                      f"  (seeds {late.min():.2f}-{late.max():.2f}, n={len(late)})  vs HPA at equal cost: {' '.join(vs)}"
                      f"  [{better}/{len(late)} better]")
            c, m, lo, hi = map(np.array, zip(*rows))
            ax.errorbar(c, m, yerr=[m - lo, hi - m], fmt="s-", capsize=3, label=f"{label}, late penalties (3 seeds)")
        ax.set_title(title)
        ax.set_xlabel("server-minutes per day (cost)")
        ax.set_ylabel("late requests (%)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"\nplot saved to {args.out}")


if __name__ == "__main__":
    main()
