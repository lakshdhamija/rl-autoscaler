"""Train the PPO agents in parallel on Modal CPUs: 2 variants x 5 late penalties x 3 seeds, 3M steps each.

The agent picks the Kubernetes rule's (HPA) target utilization each minute, on real training days of Azure and
both Huawei traces, seeing yesterday and last week (train.WEEKLY). It is trained once on normal history and once
with 30% of episodes given a misleading yesterday or last week (train.real_traffic, bad_days), and scored on the
unseen days and held-out apps of Azure and of Huawei. Results go to results/ppo-hpa/.

Usage: modal run --detach scripts/modal_train.py [--smoke] [--calibrated]  (--smoke: short runs to test the setup)
--calibrated: servers calibrated from real data (train.CALIBRATED: boot delay 0-6 minutes per episode, real request
cost), scored at every boot delay 0-6 including the unseen 3 and 5; results go to results/ppo-calibrated/.
--rebuild: the rebuilt data (apps picked on training days only), calibrated servers, normal history only, 15 runs
for each of: both domains drawn equally often (all), Azure only and Huawei only, so each domain is also tested as a
whole domain never trained on; scored on the validation sets only (every design choice is made there) at boot
delays 0, 3 and 6; results go to results/ppo-rebuild-{all,azure,huawei}/.
--tune-trials N: hyperparameter search (scripts/tune.py), N trials of 1M steps in waves of 16, scored on the
validation sets only; the study and each trial's scores are kept in results/tune/ppo/ on the volume (a smoke search in results/tune/smoke/).
--train-on all2025 (with --rebuild or --tuned): also train on the Huawei 2025 training apps, as a third domain;
results go to results/ppo-rebuild-all2025/ (or ppo-tuned-{trial}-all2025/).
--algo dqn|rppo (with --rebuild): DQN or RecurrentPPO instead of PPO, library defaults; results go to
results/{algo}-rebuild-{train_on}/. --penalties 0.03,0.1,0.3 trains only those late penalties.
--feedback 60 (with --rebuild): the agent also sees its late share and spare capacity over the last 60 minutes;
results go to results/{algo}-rebuild-{train_on}-feedback/.
--tuned N: the N best settings of that search, each trained like --rebuild all (15 runs, 3M steps, validation
sets only); results go to results/ppo-tuned-{trial}/.
--score FOLDER --panels huawei2025/val: score the saved models of a folder on more validation sets ({name}.more.json).
--final FOLDER: score the saved models of a rebuild folder once on the test sets (*.test.json next to them), and log
it in results/test-log.tsv. Then: python scripts/evaluate.py --test results/FOLDER
Runs save to the Modal volume rl-autoscaler-results, so they finish even if this laptop disconnects, and save their
progress there every 250k steps, so a run Modal preempts continues from its last save instead of starting over.
Each save prints a line, so `modal app logs` shows progress; a run silent for 90 minutes times out and is retried
from its last save (2 retries).
Fetch them with: modal volume get rl-autoscaler-results ppo-hpa results/ --force  (or ppo-calibrated, ppo-rebuild-all, ...)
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
    .pip_install("gymnasium==1.4.0", "numpy==2.4.6", "stable-baselines3==2.9.2", "sb3-contrib==2.9.2", "optuna==4.5.0", "matplotlib==3.11.2")
    .env({"PYTHONPATH": "/repo/src:/repo/scripts"})
    .add_local_dir(ROOT / "src", "/repo/src", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "scripts", "/repo/scripts", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "data", "/repo/data", ignore=["raw"])
)
app = modal.App("rl-autoscaler-ppo", image=image)
volume = modal.Volume.from_name("rl-autoscaler-results", create_if_missing=True)


# RecurrentPPO runs take ~4 hours: each 90-minute attempt continues from the last save
@app.function(cpu=2, timeout=90 * 60, retries=5, volumes={"/results": volume})
def train_one(bad_days: float, penalty: float, seed: int, steps: int, calibrated: bool = False, train_on: str = "",
              tuned: dict | None = None, folder: str = "", algo: str = "ppo", feedback: int = 0):
    """tuned: a tuning trial's settings (Optuna params, scripts/tune.py), used instead of the PPO defaults.
    algo: "ppo", "dqn" or "rppo" (train.ALGOS). feedback: minutes of recent late share and spare capacity the agent
    sees (env.ClusterConfig.feedback_window; 0 = off)."""
    import shutil
    import time
    from dataclasses import replace

    import optuna
    from tune import sample

    from rl_autoscaler.data import HUAWEI
    from rl_autoscaler.train import ALL_DATA, CALIBRATED, DOMAINS, TEST_BOOT_DELAYS, WEEKLY, PPOPolicy, score, train

    calibrated = calibrated or bool(train_on)
    CALIBRATED = replace(CALIBRATED, feedback_window=feedback)
    domains = {"": (ALL_DATA,), "all": tuple(DOMAINS.values()), "all2025": (*DOMAINS.values(), ("huawei2025",))
               }.get(train_on) or (DOMAINS[train_on],)

    folder = folder or (f"{algo}-rebuild-{train_on}{'-feedback' if feedback else ''}" if train_on else "ppo-calibrated" if calibrated else "ppo-hpa")
    name = f"hpa{'-baddays' if bad_days else ''}-{steps // 1_000_000}M_penalty-{penalty}_seed-{seed}"
    # progress saved on the volume: a run Modal preempts continues from its last save instead of starting over
    checkpoint = Path(f"/results/checkpoints/{folder}/{name}")
    volume.reload()

    def saved(done):
        print(f"{folder}/{name}: {done:,} of {steps:,} steps saved", flush=True)
        volume.commit()

    start = time.time()
    model = train(penalty, seed, steps, bad_days=bad_days, config=CALIBRATED if calibrated else WEEKLY, cost=calibrated,
                  checkpoint=checkpoint, on_save=saved, domains=domains,
                  ppo=sample(optuna.trial.FixedTrial(tuned)) if tuned else None, algo=algo)
    minutes = (time.time() - start) / 60
    splits = ("val",) if train_on else ("test_days", "test_apps")  # rebuild runs never see the test sets here
    tests = [(name, data, split) for name, data in (("azure", "azure"), ("huawei", HUAWEI)) for split in splits]
    if train_on:
        tests.append(("huawei2025", "huawei2025", "val"))
    if calibrated:  # every boot delay, each on its own; a smoke run checks one
        boots = (3,) if steps < 1_000_000 else (0, 3, 6) if train_on else TEST_BOOT_DELAYS
        scores = {f"{name}/{split}/boot-{b}": score(lambda: PPOPolicy(model), split, data,
                                                     replace(CALIBRATED, boot_delays=(b,)), cost=True)
                  for b in boots for name, data, split in tests}
    else:
        scores = {f"{name}/{split}": score(lambda: PPOPolicy(model), split, data, WEEKLY) for name, data, split in tests}
    result = {"kind": f"rebuild-{train_on}" if train_on else "calibrated" if calibrated else "hpa", "bad_days": bad_days, "penalty": penalty, "seed": seed,
              "steps": steps, "train_minutes": round(minutes, 1), **({"tuned": tuned} if tuned else {}), "algo": algo, "feedback": feedback, **scores}
    out = Path(f"/results/{folder}" if steps >= 1_000_000 else "/results/smoke")  # smoke runs stay out of results
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / f"{name}.zip")
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    shutil.rmtree(checkpoint)  # done; a later run with the same name must start fresh
    volume.commit()
    return result


@app.function(cpu=2, timeout=90 * 60, retries=2, volumes={"/results": volume})
def tune_one(trial: int, ppo: dict, steps: int, name: str):
    """One tuning trial: train with these PPO settings, then score on the validation sets only."""
    import shutil
    from dataclasses import replace

    from evaluate import DATA
    from tune import BOOTS, PANELS, PENALTY

    from rl_autoscaler.train import CALIBRATED, DOMAINS, PPOPolicy, score, train

    checkpoint = Path(f"/results/checkpoints/tune-{name}/trial-{trial}")
    volume.reload()

    def saved(done):
        print(f"trial {trial}: {done:,} of {steps:,} steps saved", flush=True)
        volume.commit()

    model = train(PENALTY, 0, steps, config=CALIBRATED, cost=True, checkpoint=checkpoint, on_save=saved,
                  domains=tuple(DOMAINS.values()), ppo=ppo)
    scores = {f"{p}/boot-{b}": score(lambda: PPOPolicy(model), "val", DATA[p.split("/")[0]],
                                     replace(CALIBRATED, boot_delays=(b,)), cost=True) for b in BOOTS for p in PANELS}
    out = Path(f"/results/tune/{name}")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"trial-{trial}.json").write_text(json.dumps({"trial": trial, "ppo": ppo, "steps": steps, **scores}, indent=1))
    shutil.rmtree(checkpoint)
    volume.commit()
    return scores


@app.function(cpu=8, timeout=8 * 3600, volumes={"/results": volume})
def tune(trials: int, steps: int, wave: int, name: str):
    """The search: Optuna asks for a wave of settings, the trials run in parallel, Optuna is told their scores. The
    study lives on the volume, so a restarted search keeps its finished trials."""
    from multiprocessing import Pool

    import optuna
    from tune import extra_cost, reference, sample

    with Pool(8) as pool:
        ref = reference(pool)
    Path(f"/results/tune/{name}").mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=name, storage=f"sqlite:////results/tune/{name}/study.db", load_if_exists=True,
                                direction="minimize", sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=wave))
    while (done := len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE]))) < trials:
        asked = [study.ask() for _ in range(min(wave, trials - done))]
        jobs = [(t.number, sample(t), steps, name) for t in asked]
        results = list(tune_one.starmap(jobs, return_exceptions=True))  # in order; read fully before the loop
        for t, result in zip(asked, results):
            if isinstance(result, Exception):
                study.tell(t, state=optuna.trial.TrialState.FAIL)
                print(f"trial {t.number} FAILED: {result!r}", flush=True)
            else:
                study.tell(t, extra_cost(result, ref))
                print(f"trial {t.number}: {study.trials[t.number].value:+.2f}% cost vs per-app HPA", flush=True)
        volume.commit()
        print(f"best so far: trial {study.best_trial.number}, {study.best_value:+.2f}%, {study.best_params}", flush=True)
    return {"best_trial": study.best_trial.number, "best_value": study.best_value, "best_params": study.best_params}


@app.function(cpu=2, timeout=90 * 60, retries=2, volumes={"/results": volume})
def score_one(folder: str, name: str, panels: list):
    """Score one saved model on more validation sets at boot delays 0, 3 and 6; never a test set."""
    from dataclasses import replace

    from evaluate import DATA

    from rl_autoscaler.train import CALIBRATED as CALIBRATED_BASE
    from rl_autoscaler.train import PPOPolicy, algo_class, score

    assert not any("test" in p for p in panels), "test sets are scored only by --final"
    meta = json.loads(Path(f"/results/{folder}/{name}.json").read_text())
    model = algo_class(meta.get("algo", "ppo")).load(f"/results/{folder}/{name}.zip", device="cpu")
    CALIBRATED = replace(CALIBRATED_BASE, feedback_window=meta.get("feedback", 0))  # the observation it was trained on
    scores = {f"{p}/boot-{b}": score(lambda: PPOPolicy(model), p.split("/")[1], DATA[p.split("/")[0]],
                                     replace(CALIBRATED, boot_delays=(b,)), cost=True)
              for b in (0, 3, 6) for p in panels}
    path = Path(f"/results/{folder}/{name}.more.json")
    volume.reload()
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **scores}, indent=1))
    volume.commit()
    return name


@app.function(cpu=2, timeout=90 * 60, retries=2, volumes={"/results": volume})
def test_one(folder: str, name: str):
    """The final test: one saved rebuild model on the test sets at boot delays 0, 3 and 6."""
    from dataclasses import replace

    from rl_autoscaler.data import HUAWEI
    from rl_autoscaler.train import CALIBRATED as CALIBRATED_BASE
    from rl_autoscaler.train import PPOPolicy, algo_class, score

    meta = json.loads(Path(f"/results/{folder}/{name}.json").read_text())
    model = algo_class(meta.get("algo", "ppo")).load(f"/results/{folder}/{name}.zip", device="cpu")
    CALIBRATED = replace(CALIBRATED_BASE, feedback_window=meta.get("feedback", 0))  # the observation it was trained on
    scores = {f"{d}/{split}/boot-{b}": score(lambda: PPOPolicy(model), split, data, replace(CALIBRATED, boot_delays=(b,)),
                                             cost=True)
              for b in (0, 3, 6) for d, data in (("azure", "azure"), ("huawei", HUAWEI), ("huawei2025", "huawei2025"))
              for split in ("test_days", "test_apps")}
    Path(f"/results/{folder}/{name}.test.json").write_text(json.dumps(scores, indent=2))
    volume.commit()
    return name


@app.local_entrypoint()
def main(smoke: bool = False, calibrated: bool = False, rebuild: bool = False, final: str = "", tune_trials: int = 0,
         score: str = "", panels: str = "huawei2025/val", tuned: int = 0, train_on: str = "", algo: str = "ppo",
         penalties: str = "", feedback: int = 0):
    if score:
        names = sorted(e.path.rsplit("/", 1)[-1][:-4] for e in volume.listdir(score) if e.path.endswith(".zip"))
        for name in score_one.starmap([(score, n, panels.split(",")) for n in names], return_exceptions=True):
            print(f"FAILED: {name!r}" if isinstance(name, Exception) else f"scored {score}/{name}")
        return
    if tune_trials:
        print(tune.remote(tune_trials, 20_000 if smoke else 1_000_000, 2 if smoke else 16, "smoke" if smoke else "ppo"))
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
    if tuned:  # the best finished trials of the search, each as a full rebuild-all set of runs
        import tempfile

        import optuna

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "study.db"
            db.write_bytes(b"".join(volume.read_file("tune/ppo/study.db")))
            study = optuna.load_study(study_name="ppo", storage=f"sqlite:///{db}")
            best = sorted(study.get_trials(states=[optuna.trial.TrialState.COMPLETE]), key=lambda t: t.value)[:tuned]
        for t in best:
            print(f"trial {t.number}: {t.value:+.2f}% cost vs per-app HPA, {t.params}")
        jobs = [(0.0, p, s, STEPS, True, on, t.params, f"ppo-tuned-{t.number}" + ("" if on == "all" else f"-{on}"))
                for t in best for on in (train_on or "all").split(",") for p in PENALTIES for s in SEEDS]
    elif rebuild:
        jobs = ([(0.0, 0.1, 0, 20_000, True, on, None, "", algo, feedback) for on in (train_on or "all,azure,huawei").split(",")] if smoke
                else [(0.0, p, s, STEPS, True, on, None, "", algo, feedback) for on in (train_on or "all,azure,huawei").split(",")
                      for p in (map(float, penalties.split(",")) if penalties else PENALTIES) for s in SEEDS])
    else:
        jobs = ([(bad, 0.1, 0, 20_000, calibrated) for bad in BAD_DAYS] if smoke
                else [(bad, p, s, STEPS, calibrated) for bad in BAD_DAYS for p in PENALTIES for s in SEEDS])
    # return_exceptions: one failed run is reported instead of cancelling the other runs
    for result in train_one.starmap(jobs, return_exceptions=True):
        if isinstance(result, Exception):
            print(f"FAILED: {result!r}")
            continue
        held_out = result["huawei/val/boot-3" if rebuild or tuned else "huawei/test_apps/boot-3" if calibrated else "huawei/test_apps"]
        print(f"{result['kind']}{' tuned' if 'tuned' in result else ''} bad days {result['bad_days']} penalty-{result['penalty']}_seed-{result['seed']}: {result['train_minutes']} min, "
              f"Huawei {'validation' if rebuild else 'held-out'} {held_out['cost_per_day']:,.0f} server-min/day, {held_out['late_pct']:.2f}% late")
