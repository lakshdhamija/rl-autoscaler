"""Train the PPO agents in parallel on Modal CPUs: 2 variants x 5 late penalties x 3 seeds, 3M steps each.

The agent picks the Kubernetes rule's (HPA) target utilization each minute, on real training days of Azure and
both Huawei traces, seeing yesterday and last week (train.WEEKLY). It is trained once on normal history and once
with 30% of episodes given a misleading yesterday or last week (train.real_traffic, bad_days), and scored on the
unseen days and held-out apps of Azure and of Huawei. Results go to results/ppo-hpa/.

Usage: modal run --detach scripts/modal_train.py [--smoke]  (--smoke: short runs to test the setup)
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
BAD_DAYS = (0.0, 0.3)  # share of training episodes with misleading history
STEPS = 3_000_000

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
def train_one(bad_days: float, penalty: float, seed: int, steps: int):
    import time

    from rl_autoscaler.data import HUAWEI
    from rl_autoscaler.train import WEEKLY, PPOPolicy, score, train

    start = time.time()
    model = train(penalty, seed, steps, bad_days=bad_days)
    minutes = (time.time() - start) / 60
    scores = {f"{name}/{split}": score(lambda: PPOPolicy(model), split, data, WEEKLY)
              for name, data in (("azure", "azure"), ("huawei", HUAWEI)) for split in ("test_days", "test_apps")}
    result = {"kind": "hpa", "bad_days": bad_days, "penalty": penalty, "seed": seed, "steps": steps,
              "train_minutes": round(minutes, 1), **scores}
    out = Path("/results/ppo-hpa" if steps >= 1_000_000 else "/results/smoke")  # smoke runs stay out of results
    out.mkdir(parents=True, exist_ok=True)
    name = f"hpa{'-baddays' if bad_days else ''}-{steps // 1_000_000}M_penalty-{penalty}_seed-{seed}"
    model.save(out / f"{name}.zip")
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


@app.local_entrypoint()
def main(smoke: bool = False):
    jobs = ([(bad, 0.1, 0, 20_000) for bad in BAD_DAYS] if smoke
            else [(bad, p, s, STEPS) for bad in BAD_DAYS for p in PENALTIES for s in SEEDS])
    # return_exceptions: one failed run is reported instead of cancelling the other runs
    for result in train_one.starmap(jobs, return_exceptions=True):
        if isinstance(result, Exception):
            print(f"FAILED: {result!r}")
            continue
        held_out = result["huawei/test_apps"]
        print(f"bad days {result['bad_days']} penalty-{result['penalty']}_seed-{result['seed']}: {result['train_minutes']} min, "
              f"Huawei held-out {held_out['cost_per_day']:,.0f} server-min/day, {held_out['late_pct']:.2f}% late")
