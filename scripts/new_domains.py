"""The trained agents on traffic from outside serverless that they never saw: NASA and ClarkNet web servers, 1995.

Each of the 30 agents (results/ppo-hpa) and HPA at targets 40-90% run on the test days, and each agent is compared
with HPA at its own cost (linear between HPA's targets), as in frontier.py. Test sets:
  nasa:             days 8-62, except days 28-34, whose own traffic is missing from the log
  nasa after gaps:  days 35-41, whose yesterday or last week falls in a log gap (real misleading history)
  clarknet:         days 8-14

  python scripts/new_domains.py   -> results/new-domains.json, results/new-domains.png
"""

import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from frontier import TARGETS, rule_late_at
from rl_autoscaler.data import episodes, load
from rl_autoscaler.env import AutoscaleEnv
from rl_autoscaler.policies import ThresholdPolicy, rollout
from rl_autoscaler.train import WEEKLY, PPOPolicy

GAPS = set(load("nasa")[1]["gap_days"])
PANELS = {"nasa": ("nasa", lambda d: d not in GAPS, "NASA web server, 1995"),
          "nasa-after-gaps": ("nasa", lambda d: 35 <= d <= 41, "NASA, the week after the log gaps"),
          "clarknet": ("clarknet", lambda d: True, "ClarkNet web server, 1995")}


def traces(panel):
    dataset, keep, _ = PANELS[panel]
    return [t for name, t in episodes("test_apps", dataset, WEEKLY.history_days) if keep(int(name.rsplit(" ", 1)[1]))]


def run(job):
    panel, policy, arg = job  # policy "hpa" with a target, or "ppo" with a model path
    if policy == "ppo":
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        model = PPO.load(arg, device="cpu")
        make = lambda: PPOPolicy(model)
    else:
        make = lambda: ThresholdPolicy(target=arg)
    ts = traces(panel)
    rows = [r for t in ts for r in rollout(AutoscaleEnv(t, WEEKLY), make())]
    load_ = sum(r["load"] for r in rows)
    return job, {"days": len(ts), "cost_per_day": float(sum(r["cost"] for r in rows) / len(ts)),
                 "late_pct": float(100 * sum(r["late"] for r in rows) / load_)}


def main():
    models = sorted(Path("results/ppo-hpa").glob("*.zip"))
    groups = defaultdict(list)  # "PPO" or "PPO, trained with misleading history" -> model paths
    for m in models:
        r = json.loads(m.with_suffix(".json").read_text())
        groups["PPO" + (", trained with misleading history" if r.get("bad_days") else "")].append(str(m))
    jobs = [(p, "hpa", t) for p in PANELS for t in TARGETS] + [(p, "ppo", str(m)) for p in PANELS for m in models]
    with Pool() as pool:
        done = dict(pool.imap_unordered(run, sorted(jobs, key=lambda j: j[1] != "ppo"), chunksize=1))

    out = {}
    fig, axes = plt.subplots(1, len(PANELS), figsize=(18, 5.5), squeeze=False)
    for ax, (p, (_, _, title)) in zip(axes.flat, PANELS.items()):
        hpa = [done[(p, "hpa", t)] for t in TARGETS]
        print(f"\n{title} ({hpa[0]['days']} days)")
        ax.plot([q["cost_per_day"] for q in hpa], [q["late_pct"] for q in hpa], "o-", label="Kubernetes rule (HPA), targets 40%-90%")
        out[p] = {"title": title, "days": hpa[0]["days"], "hpa": hpa, "groups": {}}
        for name, paths in sorted(groups.items()):
            res = [done[(p, "ppo", m)] for m in paths]
            vs = [float(100 * (q["late_pct"] / ref - 1)) for q in res if (ref := rule_late_at(q["cost_per_day"], [hpa]))]
            better = int(sum(v < 0 for v in vs))
            print(f"  {name}: {better}/{len(vs)} better than HPA at equal cost (of {len(paths)} runs)"
                  + (f", {min(vs):+.0f}% to {max(vs):+.0f}% late requests" if vs else ""))
            out[p]["groups"][name] = {"runs": dict(zip((Path(m).stem for m in paths), res)), "vs_hpa_pct": vs, "better": better}
            ax.plot([q["cost_per_day"] for q in res], [q["late_pct"] for q in res], "s", alpha=0.75, label=f"{name}, 15 runs")
        ax.set_title(title)
        ax.set_xlabel("server-minutes per day (cost)")
        ax.set_ylabel("late requests (%)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/new-domains.png", dpi=150)
    Path("results/new-domains.json").write_text(json.dumps(out, indent=1))
    print("\nsaved results/new-domains.json and results/new-domains.png")


if __name__ == "__main__":
    main()
