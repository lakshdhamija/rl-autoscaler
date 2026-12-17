"""Train the PPO agents in parallel on Modal CPUs: 5 late penalties x 3 seeds, 3M steps each.

The agent picks the Kubernetes rule's (HPA) target utilization each minute, on real training days, with calibrated
servers (boot delay 0-6 minutes per episode, real request cost). Each run is scored on the validation sets only
(every design choice is made there), at boot delays 0, 3 and 6.

Usage: modal run --detach scripts/modal_train.py --variant rise --train-on all2025 [--smoke] [--penalties 0.03,0.1]
--variant: the simulator the agent trains on (train.VARIANTS); several, comma-separated, run in one launch.
--train-on: all (Azure and Huawei 2023), all2025 (also Huawei 2025), azure or huawei; each domain drawn equally often.
Results go to results/ppo-{variant}-{train_on}/; --smoke: short runs to test the setup, kept out of results.
--score FOLDER --panels huawei2025/val: score the saved models of a folder on more validation sets ({name}.more.json).
--finetune FOLDER --variant forecast-1d: for every saved model of a folder and every validation app, fine-tune a
copy on that app's days 2-7 (FINETUNE_STEPS steps), then score it on that app's days 8 onward, the days every agent
is scored on. Results go to results/{FOLDER}-finetuned/, one file per model, in the format scripts/evaluate.py reads.
The variant must read nothing older than yesterday: Azure's validation apps have days 1-10 only, so an agent that
reads last week would have no earlier days to fine-tune on.
--more FOLDER --variant forecast-1d: the check for --finetune: the same extra steps, on the training apps the model
was trained on (Azure and Huawei 2023) instead of one app. Results go to results/{FOLDER}-more/.
--final FOLDER: score the saved models of a folder once on the test sets (*.test.json next to them), and log it in
results/test-log.tsv. Then: python scripts/evaluate.py --test results/FOLDER
Runs save to the Modal volume rl-autoscaler-results, so they finish even if this laptop disconnects, and save their
progress there every 250k steps, so a run Modal preempts continues from its last save instead of starting over.
Each save prints a line, so `modal app logs` shows progress; a run silent for 90 minutes times out and is retried
from its last save.
Fetch them with: modal volume get rl-autoscaler-results ppo-rise-all2025 results/ --force
"""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
# Cost per late request; one server-minute costs 1. Below about 1/600 (one server's capacity per minute)
# a late request costs less than a server, so the best policy runs ~1 server (a first batch at 0.001 and 0.003 did).
PENALTIES = (0.01, 0.03, 0.1, 0.3, 1.0)
SEEDS = (0, 1, 2)
STEPS = 3_000_000
FINETUNE_STEPS = 300_000  # about 35 passes over one app's 6 earlier days
FIRST_SCORED_DAY = 8  # agents are scored from day 8, after 7 history days; a fine-tuned copy trains on the days before
TRAIN_ON = {"all": ("azure", "huawei"), "all2025": ("azure", "huawei", "huawei2025"), "azure": ("azure",),
            "huawei": ("huawei",)}
VAL_SETS = {"azure": ("azure",), "huawei": ("huawei-public", "huawei-private"), "huawei2025": ("huawei2025",)}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("gymnasium==1.4.0", "numpy==2.4.6", "stable-baselines3==2.9.2")
    .env({"PYTHONPATH": "/repo/src:/repo/scripts"})
    .add_local_dir(ROOT / "src", "/repo/src", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "scripts", "/repo/scripts", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "data", "/repo/data", ignore=["raw"])
)
app = modal.App("rl-autoscaler-ppo", image=image)
volume = modal.Volume.from_name("rl-autoscaler-results", create_if_missing=True)


def scoring(variant, boot):
    """The simulator a run is scored on: as trained, at one boot delay, on the same 7-history-day episodes as HPA."""
    from dataclasses import replace

    from rl_autoscaler.train import VARIANTS

    return replace(VARIANTS[variant], boot_delays=(boot,), history_days=7)


def load_model(folder, name):
    from stable_baselines3 import PPO

    meta = json.loads(Path(f"/results/{folder}/{name}.json").read_text())
    return meta, PPO.load(f"/results/{folder}/{name}.zip", device="cpu")


@app.function(cpu=2, timeout=90 * 60, retries=2, volumes={"/results": volume})
def train_one(variant: str, train_on: str, penalty: float, seed: int, steps: int):
    import shutil
    import time

    from rl_autoscaler.train import DOMAINS, VARIANTS, PPOPolicy, score, train

    folder = f"ppo-{variant}-{train_on}"
    name = f"hpa-{steps // 1_000_000}M_penalty-{penalty}_seed-{seed}"
    # progress saved on the volume: a run Modal preempts continues from its last save instead of starting over
    checkpoint = Path(f"/results/checkpoints/{folder}/{name}")
    volume.reload()

    def saved(done):
        print(f"{folder}/{name}: {done:,} of {steps:,} steps saved", flush=True)
        volume.commit()

    start = time.time()
    model = train(penalty, seed, steps, config=VARIANTS[variant], checkpoint=checkpoint, on_save=saved,
                  domains=tuple(DOMAINS[d] for d in TRAIN_ON[train_on]))
    minutes = (time.time() - start) / 60
    boots = (3,) if steps < 1_000_000 else (0, 3, 6)  # a smoke run checks one
    scores = {f"{v}/val/boot-{b}": score(lambda: PPOPolicy(model), "val", data, scoring(variant, b), cost=True)
              for b in boots for v, data in VAL_SETS.items()}
    result = {"variant": variant, "train_on": train_on, "penalty": penalty, "seed": seed, "steps": steps,
              "train_minutes": round(minutes, 1), **scores}
    out = Path(f"/results/{folder}" if steps >= 1_000_000 else "/results/smoke")  # smoke runs stay out of results
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / f"{name}.zip")
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    shutil.rmtree(checkpoint)  # done; a later run with the same name must start fresh
    volume.commit()
    return result


@app.function(cpu=2, timeout=90 * 60, retries=2, volumes={"/results": volume})
def score_one(folder: str, name: str, panels: list):
    """Score one saved model on more validation sets at boot delays 0, 3 and 6; never a test set."""
    from rl_autoscaler.train import PPOPolicy, score

    assert not any("test" in p for p in panels), "test sets are scored only by --final"
    meta, model = load_model(folder, name)
    scores = {f"{p}/boot-{b}": score(lambda: PPOPolicy(model), p.split("/")[1], VAL_SETS[p.split("/")[0]],
                                     scoring(meta["variant"], b), cost=True)
              for b in (0, 3, 6) for p in panels}
    path = Path(f"/results/{folder}/{name}.more.json")
    volume.reload()
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **scores}, indent=1))
    volume.commit()
    return name


@app.function(cpu=1, timeout=60 * 60, retries=2, max_containers=200, volumes={"/results": volume})  # free plan: 250 at once
def finetune_one(folder: str, variant: str, name: str, val_set: str, dataset: str, app_id: str):
    """Fine-tune one saved model on one validation app's earlier days and score it on that app at boot delays 0, 3
    and 6. Each finished copy is saved on the volume, so a relaunch skips it (the volume is the checkpoint)."""
    from rl_autoscaler.data import episodes
    from rl_autoscaler.train import VARIANTS, PPOPolicy, app_name, finetune, score

    part = Path(f"/results/{folder}-finetuned/parts/{name}__{app_id}.json")
    volume.reload()
    if part.exists():
        return json.loads(part.read_text())
    meta, model = load_model(folder, name)
    config = VARIANTS[variant]
    days = [t for n, t in episodes("val", dataset, config.history_days, cost=True)
            if app_name(n) == app_id and int(n.rsplit(" ", 1)[1]) < FIRST_SCORED_DAY]
    model = finetune(model, days, meta["penalty"], meta["seed"], FINETUNE_STEPS, config)
    result = {"name": name, "app": app_id, "val_set": val_set, "train_days": len(days),
              **{f"{val_set}/val/boot-{b}": score(lambda: PPOPolicy(model), "val", dataset, scoring(variant, b),
                                                  cost=True, apps={app_id})["apps"][app_id] for b in (0, 3, 6)}}
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_text(json.dumps(result))
    volume.commit()
    return result


@app.function(cpu=1, timeout=60 * 60, retries=2, volumes={"/results": volume})
def more_one(folder: str, variant: str, name: str):
    """The check for finetune_one: FINETUNE_STEPS more steps on the training apps (not one app), scored on every
    validation app, so a gain from fine-tuning can be told apart from a gain from training longer."""
    from rl_autoscaler.train import DOMAINS, VARIANTS, PPOPolicy, finetune, real_traffic, score

    out = Path(f"/results/{folder}-more/{name}.json")
    volume.reload()
    if out.exists():
        return json.loads(out.read_text())
    meta, model = load_model(folder, name)
    config = VARIANTS[variant]
    traffic = real_traffic(tuple(DOMAINS[d] for d in TRAIN_ON["all"]), config.history_days, cost=True)
    model = finetune(model, traffic, meta["penalty"], meta["seed"], FINETUNE_STEPS, config)
    result = {"variant": variant, "base": folder, "more_steps": FINETUNE_STEPS, "penalty": meta["penalty"],
              "seed": meta["seed"],
              **{f"{v}/val/boot-{b}": score(lambda: PPOPolicy(model), "val", data, scoring(variant, b), cost=True)
                 for b in (0, 3, 6) for v, data in VAL_SETS.items()}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    volume.commit()
    return result


@app.function(cpu=2, timeout=90 * 60, retries=2, volumes={"/results": volume})
def test_one(folder: str, name: str):
    """The final test: one saved model on the test sets at boot delays 0, 3 and 6."""
    from rl_autoscaler.train import PPOPolicy, score

    meta, model = load_model(folder, name)
    scores = {f"{v}/{split}/boot-{b}": score(lambda: PPOPolicy(model), split, data, scoring(meta["variant"], b),
                                             cost=True)
              for b in (0, 3, 6) for v, data in VAL_SETS.items() for split in ("test_days", "test_apps")}
    Path(f"/results/{folder}/{name}.test.json").write_text(json.dumps(scores, indent=2))
    volume.commit()
    return name


@app.local_entrypoint()
def main(variant: str = "", train_on: str = "all", smoke: bool = False, penalties: str = "", final: str = "",
         score: str = "", panels: str = "huawei2025/val", finetune: str = "", more: str = ""):
    if more:
        names = sorted(e.path.rsplit("/", 1)[-1][:-4] for e in volume.listdir(more) if e.path.endswith(".zip"))
        out = ROOT / "results" / f"{more}-more"
        out.mkdir(parents=True, exist_ok=True)
        for name, r in zip(names, more_one.starmap([(more, variant, n) for n in names], return_exceptions=True)):
            if isinstance(r, Exception):
                print(f"FAILED: {name} {r!r}")
            else:
                (out / f"{name}.json").write_text(json.dumps(r, indent=1))
        print(f"saved {out}")
        return
    if finetune:
        from rl_autoscaler.data import load
        from rl_autoscaler.train import VARIANTS

        assert VARIANTS[variant].history_days == 1, "fine-tuning needs a variant that reads only yesterday"
        names = sorted(e.path.rsplit("/", 1)[-1][:-4] for e in volume.listdir(finetune) if e.path.endswith(".zip"))
        apps = [(v, d, a) for v, sets in VAL_SETS.items() for d in sets for a in load(d)[1]["val_apps"]]
        jobs = [(finetune, variant, n, v, d, a) for n in names for v, d, a in apps]
        print(f"{len(names)} models x {len(apps)} apps = {len(jobs)} fine-tuned copies")
        parts = [p for p in finetune_one.starmap(jobs, return_exceptions=True) if not isinstance(p, Exception)]
        print(f"{len(parts)} of {len(jobs)} done")
        out = ROOT / "results" / f"{finetune}-finetuned"
        out.mkdir(parents=True, exist_ok=True)
        for n in names:  # one file per model, as scripts/evaluate.py reads it
            mine = [p for p in parts if p["name"] == n]
            result = {"variant": variant, "base": finetune, "finetune_steps": FINETUNE_STEPS,
                      **json.loads((ROOT / "results" / finetune / f"{n}.json").read_text()) | {"steps": STEPS}}
            result = {k: v for k, v in result.items() if "/" not in k}
            for key in sorted({k for p in mine for k in p if "/boot-" in k}):
                per_app = {p["app"]: p[key] for p in mine if key in p}
                cost, late, dropped, load_, days = (sum(x) for x in zip(*per_app.values()))
                result[key] = {"cost_per_day": cost / days, "late_pct": 100 * late / load_,
                               "dropped_pct": 100 * dropped / load_, "apps": per_app}
            (out / f"{n}.json").write_text(json.dumps(result, indent=1))
        print(f"saved {out}")
        return
    if score:
        names = sorted(e.path.rsplit("/", 1)[-1][:-4] for e in volume.listdir(score) if e.path.endswith(".zip"))
        for name in score_one.starmap([(score, n, panels.split(",")) for n in names], return_exceptions=True):
            print(f"FAILED: {name!r}" if isinstance(name, Exception) else f"scored {score}/{name}")
        return
    if final:
        import subprocess
        from datetime import date

        names = sorted(e.path.rsplit("/", 1)[-1][:-4] for e in volume.listdir(final) if e.path.endswith(".zip"))
        rev = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        with open(ROOT / "results/test-log.tsv", "a") as log:  # every look at the test sets is on record
            log.write(f"{date.today()}\t{rev}\tmodal_train.py --final {final}\t{len(names)} models\n")
        for name in test_one.starmap([(final, n) for n in names], return_exceptions=True):
            print(f"FAILED: {name!r}" if isinstance(name, Exception) else f"tested {final}/{name}")
        return
    variants = variant.split(",")
    chosen = [float(p) for p in penalties.split(",")] if penalties else PENALTIES
    jobs = ([(v, train_on, 0.1, 0, 20_000) for v in variants] if smoke
            else [(v, train_on, p, s, STEPS) for v in variants for p in chosen for s in SEEDS])
    # return_exceptions: one failed run is reported instead of cancelling the other runs
    for result in train_one.starmap(jobs, return_exceptions=True):
        if isinstance(result, Exception):
            print(f"FAILED: {result!r}")
            continue
        h = result["huawei/val/boot-3"]
        print(f"{result['variant']} penalty-{result['penalty']}_seed-{result['seed']}: {result['train_minutes']} min, "
              f"Huawei 2023 validation {h['cost_per_day']:,.0f} server-min/day, {h['late_pct']:.2f}% late")
