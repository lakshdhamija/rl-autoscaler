"""Bad-history test: what happens when yesterday or last week was not a good guide.

Each test trace has 7 history days, then the day the policy acts on. A scenario changes one history day
before the policies see it: yesterday (the day just before) or last week (7 days before).
  quiet:   that day at 20% of its load (a holiday, a partial outage)
  spike:   that day at 3x its load (a launch, an incident, a load test)
  missing: that day all zero (an outage, or a gap in the metrics)
The day being served never changes, so only the guide gets worse. The Kubernetes rule (HPA) reads only the
last minute, so a changed yesterday reaches it only at midnight (the day starts with servers sized for
yesterday's last minute). Each PPO run is compared with HPA under the same scenario, at equal cost.

  python scripts/stress.py [--folder results/ppo-hpa] [--seeds 0 1 2]   -> results/stress-hpa.json
"""

import argparse
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from frontier import WEEKLY_PANELS, rule_late_at
from rl_autoscaler.data import HUAWEI
from rl_autoscaler.policies import ThresholdPolicy
from rl_autoscaler.train import WEEKLY, PPOPolicy, score

DAY = 1440
SCENARIOS = {"normal": None, "yesterday quiet": (6, 0.2), "yesterday spike": (6, 3.0), "yesterday missing": (6, 0.0),
             "last week quiet": (0, 0.2), "last week spike": (0, 3.0), "last week missing": (0, 0.0)}
TARGETS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class Change:
    """Scale one history day of a trace (picklable, for the process pool)."""

    def __init__(self, scenario):
        self.day, self.factor = SCENARIOS[scenario]

    def __call__(self, trace):
        trace = trace.copy()
        trace[self.day * DAY:(self.day + 1) * DAY] *= self.factor
        return trace


def run(job):
    scenario, panel, policy, arg = job  # policy "hpa" with a target, or "ppo" with a model path
    data, split = panel.split("/")
    if policy == "ppo":
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        model = PPO.load(arg, device="cpu")
        kind = json.loads(Path(arg).with_suffix(".json").read_text())["kind"]
        make = lambda: PPOPolicy(model, kind)
    else:
        make = lambda: ThresholdPolicy(target=arg)
    change = Change(scenario) if SCENARIOS[scenario] else None
    return job, score(make, split, "azure" if data == "azure" else HUAWEI, WEEKLY, change)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="results/ppo-hpa")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default="results/stress-hpa.json")
    args = parser.parse_args()
    models = [p for p in sorted(Path(args.folder).glob("*.zip")) if int(p.stem.rsplit("seed-", 1)[1]) in args.seeds]
    groups = defaultdict(list)  # "hpa" or "hpa, trained with misleading history" -> model paths
    for m in models:
        r = json.loads(m.with_suffix(".json").read_text())
        groups[r["kind"] + (", trained with misleading history" if r.get("bad_days") else "")].append(str(m))
    jobs = [(s, p, "hpa", t) for s in SCENARIOS for p in WEEKLY_PANELS for t in TARGETS]
    jobs += [(s, p, "ppo", str(m)) for s in SCENARIOS for p in WEEKLY_PANELS for m in models]
    with Pool() as pool:
        done = dict(pool.imap_unordered(run, sorted(jobs, key=lambda j: j[2] != "ppo"), chunksize=1))

    out = []
    for s in SCENARIOS:
        print(f"\n{s}")
        for p, title in WEEKLY_PANELS.items():
            hpa = [done[(s, p, "hpa", t)] for t in TARGETS]
            line = [f"  {title:28}"]
            for name, paths in groups.items():
                vs = [(done[(s, p, "ppo", m)]["late_pct"], rule_late_at(done[(s, p, "ppo", m)]["cost_per_day"], [hpa]))
                      for m in paths]
                vs = [100 * (late / ref - 1) for late, ref in vs if ref]
                line.append(f"PPO {name} vs HPA: {sum(v < 0 for v in vs)}/{len(vs)} better (of {len(paths)} runs), {min(vs):+.0f}% to {max(vs):+.0f}%"
                            if vs else f"PPO {name}: outside HPA's cost range")
            print(" | ".join(line))
            out.append({"scenario": s, "panel": p, "hpa": hpa,
                        "ppo": {Path(m).stem: done[(s, p, "ppo", str(m))] for m in models}})
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
