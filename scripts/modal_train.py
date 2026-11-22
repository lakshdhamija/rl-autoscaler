"""Train the PPO agents in parallel on Modal CPUs: kinds x 5 late penalties x 3 seeds.

Batches:
  azure  (week of 9 Nov): "plain" learns to scale from nothing (10M steps); "residual" learns a correction
         of -5..+5 servers to the "same time yesterday" rule (3M steps). Mixed traffic: real Azure training
         days and fitted synthetic days, 50/50. Scored on the Azure unseen days and held-out apps.
  hpa    (week of 16 Nov): "hpa", the agent picks the Kubernetes rule's (HPA) target utilization each minute,
         3M steps, on real training days of Azure and both Huawei traces, seeing yesterday and last week
         (train.WEEKLY); trained once on normal days and once with 30% of episodes given a misleading yesterday
         or last week (train.real_traffic, bad_days). Scored on the unseen days and held-out apps of Azure and
         of Huawei.
Results go to results/ppo/ and results/ppo-hpa/.

Usage: modal run --detach scripts/modal_train.py [--batch hpa] [--smoke]  (--smoke: short runs to test the setup)
Runs save to the Modal volume rl-autoscaler-results, so they finish even if this laptop disconnects.
Fetch them with: modal volume get rl-autoscaler-results ppo-hpa results/ --force
"""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
# Cost per late request; one server-minute costs 1. Below about 1/600 (one server's capacity per minute)
# a late request costs less than a server, so the best policy runs ~1 server (a first batch at 0.001 and 0.003 did).
PENALTIES = (0.01, 0.03, 0.1, 0.3, 1.0)
SEEDS = (0, 1, 2)
# batch -> (kind, share of episodes with a bad history day, steps)
BATCHES = {"azure": [("plain", 0.0, 10_000_000), ("residual", 0.0, 3_000_000)],
           "hpa": [("hpa", 0.0, 3_000_000), ("hpa", 0.3, 3_000_000)]}
FOLDERS = {"azure": "ppo", "hpa": "ppo-hpa"}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("gymnasium==1.4.0", "numpy==2.4.6", "stable-baselines3==2.9.2")
    .env({"PYTHONPATH": "/repo/src"})
    .add_local_dir(ROOT / "src", "/repo/src", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "data", "/repo/data", ignore=["raw"])
)
app = modal.App("rl-autoscaler-ppo", image=image)
volume = modal.Volume.from_name("rl-autoscaler-results", create_if_missing=True)


@app.function(cpu=2, timeout=4 * 3600, volumes={"/results": volume})
def train_one(batch: str, kind: str, bad_days: float, penalty: float, seed: int, steps: int):
    import time

    from rl_autoscaler.data import HUAWEI
    from rl_autoscaler.train import WEEKLY, PPOPolicy, score, train

    weekly = batch != "azure"
    start = time.time()
    model = train(penalty, seed, steps, kind=kind, weekly=weekly, bad_days=bad_days)
    minutes = (time.time() - start) / 60
    policy = lambda: PPOPolicy(model, kind)
    if weekly:
        scores = {f"{name}/{split}": score(policy, split, data, WEEKLY)
                  for name, data in (("azure", "azure"), ("huawei", HUAWEI)) for split in ("test_days", "test_apps")}
    else:
        scores = {split: score(policy, split) for split in ("test_days", "test_apps")}
    result = {"kind": kind, "weekly": weekly, "bad_days": bad_days, "penalty": penalty, "seed": seed, "steps": steps,
              "train_minutes": round(minutes, 1), **scores}
    out = Path(f"/results/{FOLDERS[batch]}" if steps >= 1_000_000 else "/results/smoke")  # smoke runs stay out of results
    out.mkdir(parents=True, exist_ok=True)
    name = f"{kind}{'-baddays' if bad_days else ''}-{steps // 1_000_000}M_penalty-{penalty}_seed-{seed}"
    model.save(out / f"{name}.zip")
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


@app.local_entrypoint()
def main(batch: str = "hpa", smoke: bool = False):
    runs = BATCHES[batch]
    jobs = ([(batch, kind, bad, 0.1, 0, 20_000) for kind, bad, _ in runs] if smoke
            else [(batch, kind, bad, p, s, steps) for kind, bad, steps in runs for p in PENALTIES for s in SEEDS])
    # return_exceptions: one failed run is reported instead of cancelling the other runs
    for result in train_one.starmap(jobs, return_exceptions=True):
        if isinstance(result, Exception):
            print(f"FAILED: {result!r}")
            continue
        key = "huawei/test_apps" if result["weekly"] else "test_apps"
        print(f"{result['kind']} bad days {result['bad_days']} penalty-{result['penalty']}_seed-{result['seed']}: {result['train_minutes']} min, held-out "
              f"{result[key]['cost_per_day']:,.0f} server-min/day, {result[key]['late_pct']:.2f}% late")
