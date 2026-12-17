# rl-autoscaler

Can a reinforcement learning (RL) policy keep fewer requests waiting than the Kubernetes autoscaler, at the same cost, by learning when to keep spare servers? Humanitarians AI RL Environments project.

## Problem

Threshold autoscalers, such as the Kubernetes Horizontal Pod Autoscaler (HPA), react to load after it arrives, and new servers take minutes to boot. In real traffic most bursts jump in a single minute, so no policy can react to them in time: the only defence is spare capacity. But many bursts repeat at the same time each day, so a policy can learn when spare capacity pays off.

## Data

Real traffic comes from the [Azure Functions Trace 2019](https://github.com/Azure/AzurePublicDataset) (Shahrad et al., USENIX ATC 2020), licensed [CC-BY 4.0](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). [prepare_azure.py](scripts/prepare_azure.py) sums the HTTP-triggered functions of each app per minute and keeps 67 busy apps that vary, judged on the training days only (rule in [the metadata](data/azure2019_http_apps.json)); ids are shortened. 35 apps are for training (days 1-10) and 12 for validation; unseen days 11-14 and 20 held-out apps are for testing.

Multi-week traffic comes from the [Huawei Cloud traces 2023](https://github.com/sir-lab/data-release) (Joosen et al., ACM SoCC 2023), licensed CC BY 4.0. [prepare_huawei.py](scripts/prepare_huawei.py) keeps 49 busy functions by the same rule, plus a check that drops functions with load-test or outage days: 13 from the public trace (26 days) and 36 from the private trace (its longest run of consecutive days, 33). 30% of the functions are held out for testing and a quarter of the rest for validation, and the last 7 days are the unseen days.

Newer traffic comes from the [Huawei Public time series 2025](https://github.com/sir-lab/data-release/blob/main/README_data_release_2025.md) (Joosen et al., EuroSys 2025), licensed CC BY 4.0. [prepare_huawei2025.py](scripts/prepare_huawei2025.py) keeps 41 busy functions from regions 1 to 5 over 31 days by the same rule (22 for training, 7 for validation, 12 held out), each with its own request cost.

An app needs at least 100 requests per minute: below that, counting noise is much of its minute-to-minute change once it is scaled to the cluster. Results before the week of 30 Nov used an earlier selection (at least 500 per minute, judged on every day: 19 Azure apps and 34 Huawei functions; data at commit 67df2c1).

Measured server behaviour, for the calibrated servers. Request cost: Huawei Private records each function's mean run time per minute (`function_delay_minute`, same release); [prepare_huawei_cost.py](scripts/prepare_huawei_cost.py) turns it into a cost per request, the run time in that minute over the function's median on the training days, capped at 0.2x to 5x (0.45% of minutes). Boot delay: in the [Huawei Public cold start traces 2025](https://github.com/sir-lab/data-release/blob/main/README_data_release_2025.md) (Joosen et al., Serverless Cold Starts and Where to Find Them, EuroSys 2025, CC BY 4.0), pods start in 0.8 s at the median and within 15 s for 99% of 2.07 million cold starts in Region 2; Linux VMs take about 56 s (AWS) to 124 s (GCP) on average, with stragglers of minutes (Hao et al., An Empirical Analysis of VM Startup Times in Public IaaS Clouds, IEEE CLOUD 2021). So the boot delay is swept from 0 to 6 minutes.

Measured on the Azure training days: per-minute noise around 15%, about 24 bursts per app per day, and 72% of bursts peak in their first minute.

## Approach

- `AutoscaleEnv` ([env.py](src/rl_autoscaler/env.py)) is a Gymnasium environment. One step is one minute. The agent adds or removes up to 5 servers (600 requests per minute each); new servers serve after a boot delay but are billed at once. Requests not served in the minute they arrive are late; past 2 minutes of queue they are dropped. Each episode is 8 days: 7 days of history, then the day the agent acts on.
- Observation: the last 10 minutes of load, yesterday's (and last week's) load for the next 10 minutes, running and booting servers, queue size, time of day, the boot delay. The variants (`train.VARIANTS`) add inputs from yesterday: a forecast (the busiest of yesterday's next boot delay + 1 minutes, times how busy the last 10 minutes are compared with the same minutes yesterday); the rise, that forecast over the current load (2 = about to double); and the mismatch, how far today's last hour was from yesterday's same hour in shape (0 = today repeats yesterday), so the agent can tell when yesterday is a guide.
- Reward: minus server cost, minus a penalty per late request.
- Baseline ([policies.py](src/rl_autoscaler/policies.py)): the HPA rule as Kubernetes documents it (desired servers = load / (capacity × target), 10% tolerance, 5-minute scale-down window), swept over targets from 40% to 90%. The first weeks also used rules we wrote ourselves (a linear-trend forecast and "same time yesterday"); they are not production autoscalers, so they are no longer baselines, and their code is at [commit 35e922d](https://github.com/lakshdhamija/rl-autoscaler/tree/35e922d).
- Agent ([train.py](src/rl_autoscaler/train.py)): PPO (Stable-Baselines3) picks HPA's target utilization (40% to 90%) every minute, so it decides when to keep spare servers, and HPA turns that into a server count.
- Calibrated servers (`train.CALIBRATED`): each episode draws a boot delay of 0, 1, 2, 4 or 6 minutes, and the agent sees it; 3 and 5 minutes are kept for testing. Requests carry their real cost per minute, so servers serve work (requests × cost) and HPA scales on that CPU-like load, as in production. Huawei Private functions use their own cost; every other trace borrows a stretch of one, training traces from the training functions' training days and test traces from the held-out functions, so no test cost is trained on.
- Validation and test: every design choice (late penalty, tuning, algorithm) is made on the validation apps, on training days only. The test sets are scored once, at the end (`modal_train.py --final`, then `evaluate.py --test`), and every look at them is logged in `results/test-log.tsv`. [evaluate.py](scripts/evaluate.py) runs HPA at every target from 20% to 95% in steps of 1% and compares each app with HPA on that app alone, at the app's own cost; the median over apps gives one score per run, so a few large apps cannot decide it. The 95% ranges come from resampling the apps and the runs, with the runs summarised by their interquartile mean (Agarwal et al., NeurIPS 2021).
- Training draws each domain (Azure, Huawei 2023, and optionally Huawei 2025) equally often, so the smaller one is not drowned out.

## Results so far

In the first week, a "same time yesterday" rule we wrote cut late requests on the 5 Azure held-out apps from 5.47% (Kubernetes rule) to 1.17%, which showed that daily repetition is a signal to learn. Its code, the synthetic traffic generator and the comparison are at [commit 35e922d](https://github.com/lakshdhamija/rl-autoscaler/tree/35e922d).

### PPO (week of 9 Nov)

Plain PPO (learning from scratch) and residual PPO (adjusting "same time yesterday" by -5 to +5 servers) did not beat that rule at equal cost; the best only tied it. Code and results are at [commit 35e922d](https://github.com/lakshdhamija/rl-autoscaler/tree/35e922d).

### Earlier data and yardstick (weeks of 16 to 30 Nov)

PPO that picks HPA's target every minute beat HPA with one fixed target on most unseen days of Azure and Huawei, but lost on bursty held-out apps and on web-server logs it never saw; training with misleading history made it hold up better when yesterday was wrong. Those comparisons used HPA at 6 targets and pooled the apps, which flattered the agent: the stricter yardstick below shows a smaller gain. Code and results, including the misleading-history test and calibrated servers, are at [commit c1b4565](https://github.com/lakshdhamija/rl-autoscaler/tree/c1b4565).

### Validation on the rebuilt data

**Pass criteria (fixed before retraining).** The main score compares each app with HPA at that app's own cost; the median over apps gives one number per run, and the interquartile mean over the 15 runs gives the score. The agent passes a data set when, at every boot delay scored:
- the main score is below 0 and its 95% range is entirely below 0;
- at least 12 of 15 runs have fewer late requests than HPA;
- no run has more than 10% more late requests than HPA.

Huawei 2023 must pass. On Azure and Huawei 2025, even a perfect use of yesterday's traffic gains at most about 5% within the agent's choices (40% to 90%; see below), so there the agent must not be worse than HPA: main score at or below 0, and no run more than 10% worse. The locked test is run once, only after the validation sets meet these criteria. The result counts only if the test sets meet them too.

Plain PPO, all 15 runs (5 late penalties × 3 seeds), on the validation apps ([evaluate-val-ppo-rebuild-all+ppo-rebuild-azure+ppo-rebuild-huawei.json](results/evaluate-val-ppo-rebuild-all+ppo-rebuild-azure+ppo-rebuild-huawei.json)). Main score, change in late requests at the same cost, with 95% range:

| Validation set | Boot 0 min | Boot 3 min | Boot 6 min |
|---|---|---|---|
| Huawei 2023 | -8.6% (-17.9 to -0.9), passes | -5.8% (-17.0 to +1.7) | -1.9% (-12.8 to +4.5) |
| Azure | +5.0% (-0.7 to +16.5) | +7.2% (+0.7 to +17.0) | +6.6% (+2.2 to +18.1) |
| Huawei 2025 | +26.6% (-0.9 to +205.0) | +23.3% (+3.6 to +63.1) | +15.9% (+2.8 to +43.3) |

The agent passes only on Huawei 2023 with instant boots. On Azure and Huawei 2025 it is behind HPA.

How much yesterday's traffic could give at most (a check, not a baseline): HPA that acts on a forecast from yesterday (the busiest of yesterday's next boot delay + 1 minutes, times how busy the last 10 minutes are compared with the same minutes yesterday), turned into a target from 40% to 90% each minute as the agent would have to. Main score at base targets of 50% to 80% and boot delays of 0 to 6 minutes: Huawei 2023 -3% to -18%, Azure +1% to -10% (mostly -1% to -5%), Huawei 2025 +19% to -1% (about 0). Azure traffic often does not repeat from one day to the next, and on Huawei 2025 HPA already has under 1% late requests.

### Everything tried (week of 7 Dec)

Thirteen versions of the agent, each trained 15 times (5 late penalties × 3 seeds; RecurrentPPO 9), 189 runs in all, scored the same way on the validation apps. Main score at boot delays of 0 / 3 / 6 minutes, change in late requests against HPA at the same cost (lower is better; **bold** meets the pass criteria):

| Version | Huawei 2023 | Azure | Huawei 2025 |
|---|---|---|---|
| Plain PPO (Azure + Huawei 2023) | **-8.6** / -5.8 / -1.9 | +5.0 / +7.2 / +6.6 | +26.6 / +23.3 / +15.9 |
| DQN | +2.5 / +0.7 / +6.4 | +11.1 / +11.5 / +18.9 | +26.7 / +42.9 / +44.8 |
| RecurrentPPO (9 runs) | **-8.2** / -5.9 / -2.2 | +2.9 / +6.6 / +8.2 | +24.4 / +17.9 / +17.1 |
| PPO with tuned settings | -4.6 / -1.0 / +4.1 | +9.2 / +13.7 / +20.5 | +38.1 / +61.5 / +54.5 |
| Trained on Azure only | -7.0 / -5.3 / -1.9 | +4.0 / +6.4 / +6.1 | +27.6 / +16.9 / +9.6 |
| Trained on Huawei 2023 only | **-9.6** / -6.6 / -2.2 | +1.0 / +5.7 / +9.2 | +21.8 / +15.6 / +12.6 |
| Trained on all three | -4.3 / -3.5 / -0.7 | +3.6 / +4.9 / +6.8 | +21.3 / +15.5 / +12.2 |
| Tuned settings, all three | -5.8 / -1.7 / +4.7 | +12.2 / +18.6 / +23.4 | +49.8 / +45.0 / +39.6 |
| Feedback input, all three | -5.1 / -1.4 / +0.8 | +2.7 / +8.8 / +10.2 | +16.2 / +9.4 / +6.0 |
| Forecast input, 7 days of history | -6.0 / -6.1 / -2.4 | +5.3 / +7.9 / +6.9 | +26.5 / +19.5 / +12.0 |
| Forecast input, 1 day of history | -8.7 / -5.6 / -3.5 | +2.9 / +9.1 / +10.1 | +21.3 / +29.2 / +13.7 |
| Rise input, all three | -3.2 / -2.4 / -1.0 | +7.4 / +9.2 / +11.3 | +25.6 / +16.3 / +15.9 |
| Rise + match inputs, all three | -3.6 / -3.4 / -1.9 | +8.5 / +11.6 / +12.2 | +33.6 / +26.4 / +4.4 |

No version meets the criteria. Three pass on Huawei 2023 with instant boots only, and none is at or below HPA on Azure or Huawei 2025: learning method, tuned settings, training data and extra inputs each move the score by a few points. The agent beats HPA only where traffic repeats each day. Scores are in `results/evaluate-val-*.json`; the code for DQN, RecurrentPPO, the settings search (Optuna) and the feedback input is at [commit c1b4565](https://github.com/lakshdhamija/rl-autoscaler/tree/c1b4565).

### One fine-tuned copy per app (week of 14 Dec)

Each of the 15 "forecast, 1 day" agents is copied once per validation app (405 copies). Each copy trains 300,000 more steps on its app's days 2 to 7, then is scored on that app's days 8 onward, the same days as every result above. This agent reads only yesterday; plain PPO reads last week, so on Azure (training days 1 to 10) it has no days before day 8 to fine-tune on. The check row trains the same agents 300,000 more steps on the training apps instead of one app. Main score at boot delays of 0 / 3 / 6 minutes (lower is better; **bold** meets the pass criteria):

| Version | Huawei 2023 | Azure | Huawei 2025 |
|---|---|---|---|
| Forecast input, 1 day of history | -8.7 / -5.6 / -3.5 | +2.9 / +9.1 / +10.1 | +21.3 / +29.2 / +13.7 |
| Check: 300,000 more steps on the training apps | -6.8 / -6.9 / -3.6 | +2.8 / +6.9 / +6.8 | +29.0 / +28.0 / +9.5 |
| Fine-tuned on each app's days 2 to 7 | **-16.3** / **-15.2** / **-11.0** | +0.9 / +2.9 / +3.6 | +13.9 / +10.1 / +3.1 |

Fine-tuning meets the criteria on Huawei 2023 at every boot delay (14, 15 and 14 of 15 runs better than HPA), and brings Azure and Huawei 2025 closer to HPA, still above it. The check row barely moves, so the gain comes from the app's own past, not from training longer. Scores are in `results/evaluate-val-ppo-forecast-1d+ppo-forecast-1d-more+ppo-forecast-1d-finetuned.json`.

## Run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,train]'
pytest
python scripts/evaluate.py results/ppo-rebuild-all results/ppo-rebuild-azure results/ppo-rebuild-huawei
```

To train the agents again: `modal setup`, then `modal run --detach scripts/modal_train.py --variant rise --train-on all2025`, then `modal volume get rl-autoscaler-results ppo-rise-all2025 results/ --force`. To fine-tune a copy per validation app: `modal run scripts/modal_train.py --finetune ppo-forecast-1d --variant forecast-1d` (results in `results/ppo-forecast-1d-finetuned/`), and the check with `--more` in place of `--finetune`. Each run is scored on the validation sets only; runs save their progress on the volume every 250,000 steps, so a run Modal restarts continues from its last save. The trained models stay on the volume.

The processed data is in `data/`. To rebuild it, download the traces into `data/raw/azure2019`, `data/raw/huawei2023` and `data/raw/huawei2025` (links in the scripts), `pip install -e '.[data]'`, and run `python scripts/prepare_azure.py`, `python scripts/prepare_huawei.py` and `python scripts/prepare_huawei2025.py`; for the request cost, download `function_delay_minute.zip` (link in the script) into `data/raw/huawei2023/private-metrics` and run `python scripts/prepare_huawei_cost.py`.

## Plan

- Week of 2 Nov: environment, baselines, real traffic, fitted synthetic traffic, tests (done; code at 35e922d).
- Week of 9 Nov: plain and residual PPO with Stable-Baselines3 on Modal (done; code at 35e922d).
- Week of 16 Nov: Huawei multi-week traces; HPA as the only baseline; PPO that sets HPA's target; training and testing with misleading history (done; code at c1b4565).
- Week of 23 Nov: web-server logs as test-only traffic; the agents tested on traffic they never saw (done; code at c1b4565).
- Week of 30 Nov: servers calibrated from measured data, with boot delays of 0 to 6 minutes and real request cost, so HPA scales on CPU as in production; apps picked on training days only, a validation group, Huawei 2025 data and training balanced across datasets (done, results above).
- Week of 7 Dec: a stricter yardstick (HPA at 76 targets, every app weighted equally, pass criteria fixed before retraining); a forecast input from yesterday's traffic; 13 versions of the agent compared (done, results above).
- Week of 14 Dec: fine-tune a copy of each agent for each app on that app's earlier days (done, results above).
- Then: final tests, report, `SKILL.md`.
