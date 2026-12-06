"""Calibrated servers: the agents (train.CALIBRATED) against the Kubernetes rule (HPA) at every boot delay, 0 to 6 minutes.

The agents trained on boot delays 0, 1, 2, 4 and 6 minutes and with real request costs; 3 and 5 minutes are never
trained on. At each boot delay and test set, each run is compared with HPA at its own cost (linear between HPA's
targets 40%-90%, frontier.rule_late_at). Without agent results it prints only HPA.

  modal run --detach scripts/modal_train.py --calibrated
  modal volume get rl-autoscaler-results ppo-calibrated results/ --force
  python scripts/calibrated.py   -> results/calibrated.json, results/calibrated.png
"""

import json
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from frontier import PANELS, TARGETS, rule_late_at
from rl_autoscaler.data import HUAWEI
from rl_autoscaler.policies import ThresholdPolicy
from rl_autoscaler.train import CALIBRATED, TEST_BOOT_DELAYS, TRAIN_BOOT_DELAYS, score

GROUPS = {"normal history": ("#257de0", "o"), "misleading history": ("#f47230", "s")}


def hpa(job):
    panel, boot, target = job
    data, split = panel.split("/")
    config = replace(CALIBRATED, boot_delays=(boot,))
    return job, score(lambda: ThresholdPolicy(target=target), split, "azure" if data == "azure" else HUAWEI, config, cost=True)


def main():
    with Pool() as pool:
        rule = dict(pool.map(hpa, [(p, b, t) for p in PANELS for b in TEST_BOOT_DELAYS for t in TARGETS]))
    runs = defaultdict(list)
    for path in sorted(Path("results/ppo-calibrated").glob("*.json")):
        r = json.loads(path.read_text())
        runs["misleading history" if r["bad_days"] else "normal history"].append(r)

    out = {}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), squeeze=False)
    for ax, (panel, title) in zip(axes.flat, PANELS.items()):
        out[panel] = {}
        print(f"\n{title}: HPA at 70% late %, then runs better than HPA at equal cost")
        for b in TEST_BOOT_DELAYS:
            curve = [rule[(panel, b, t)] for t in TARGETS]
            out[panel][b] = {"hpa": dict(zip(map(str, TARGETS), curve)), "groups": {}}
            line = f"  boot {b} min{' (unseen)' if b not in TRAIN_BOOT_DELAYS else '         '}: HPA {curve[3]['late_pct']:5.2f}%"
            for name, group in runs.items():
                vs = []
                for r in group:
                    q = r[f"{panel}/boot-{b}"]
                    if ref := rule_late_at(q["cost_per_day"], [curve]):
                        vs.append(float(100 * (q["late_pct"] / ref - 1)))
                better = int(sum(v < 0 for v in vs))
                out[panel][b]["groups"][name] = {"vs_hpa_pct": vs, "better": better, "runs": len(group)}
                line += f" | {name}: {better}/{len(group)}" + (f", median {np.median(vs):+.0f}%" if vs else "")
            print(line)
        for x in (b for b in TEST_BOOT_DELAYS if b not in TRAIN_BOOT_DELAYS):
            ax.axvspan(x - 0.4, x + 0.4, color="#000000", alpha=0.06, lw=0)
        ax.axhline(0, color="#6b6b6b", lw=1.5, ls="--")
        ax.text(-0.45, 0, "HPA", va="bottom", ha="left", fontsize=9, color="#3d3d3d")
        ends = []
        for name, (color, marker) in GROUPS.items():
            pts = [(b, out[panel][b]["groups"][name]["vs_hpa_pct"]) for b in TEST_BOOT_DELAYS
                   if out[panel][b]["groups"].get(name, {}).get("vs_hpa_pct")]
            if not pts:
                continue
            xs, med = [b for b, _ in pts], [np.median(v) for _, v in pts]
            ax.fill_between(xs, [min(v) for _, v in pts], [max(v) for _, v in pts], color=color, alpha=0.12, lw=0)
            ax.plot(xs, med, color=color, lw=2, marker=marker, ms=8, label=f"PPO, {name} (median, band = all runs)")
            ends.append((med[-1], name, xs[-1]))
        if len(ends) == 2 and abs(ends[0][0] - ends[1][0]) < 0.06 * np.ptp(ax.get_ylim()):  # labels would overlap
            ends.sort()
            shifts = (-6, 6)
        else:
            shifts = (0,) * len(ends)
        for (y, name, x), dy in zip(ends, shifts):
            ax.annotate(name, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9, color="#3d3d3d")
        ax.set_title(title)
        ax.set_xticks(TEST_BOOT_DELAYS)
        ax.set_xlim(-0.5, TEST_BOOT_DELAYS[-1] + 1.6)
        ax.set_xlabel("server boot delay (minutes); shaded = never trained on")
        ax.set_ylabel("late requests vs HPA at the same cost (%)")
        ax.grid(alpha=0.3)
    if runs:
        axes.flat[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Calibrated servers: below 0 means fewer late requests than HPA at the same cost")
    fig.tight_layout()
    fig.savefig("results/calibrated.png", dpi=150)
    Path("results/calibrated.json").write_text(json.dumps(out, indent=1))
    print("\nsaved results/calibrated.json and results/calibrated.png")


if __name__ == "__main__":
    main()
