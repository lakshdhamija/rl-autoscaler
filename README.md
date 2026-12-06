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

Test-only traffic from outside serverless, never trained on: two web-server logs from the [Internet Traffic Archive](https://ita.ee.lbl.gov/html/traces.html), freely redistributable. [prepare_new_domains.py](scripts/prepare_new_domains.py) counts their requests per minute: NASA Kennedy Space Center (62 days, July-August 1995, 38.8 requests per minute; no requests logged on 28-31 July, nor on 1-3 August, when the server was shut down for a hurricane) and ClarkNet (14 days, August-September 1995, 165 per minute). A trace must average at least 16 requests per minute, or counting noise alone passes 25% once it is scaled to the cluster; this drops the Saskatchewan log (7.8 per minute). BurstGPT's LLM requests are not used yet: an almost empty first week, 3 weeks with no requests and days from 0 to over 100,000 requests need their own handling.

## Approach

- `AutoscaleEnv` ([env.py](src/rl_autoscaler/env.py)) is a Gymnasium environment. One step is one minute. The agent adds or removes up to 5 servers (600 requests per minute each); new servers serve after a 3-minute boot delay (calibrated servers: see below) but are billed at once. Requests not served in the minute they arrive are late; past 2 minutes of queue they are dropped. Each episode is 8 days: 7 days of history, then the day the agent acts on.
- Observation: the last 10 minutes of load, yesterday's and last week's load for the next 10 minutes, running and booting servers, queue size, time of day.
- Reward: minus server cost, minus a penalty per late request.
- Baseline ([policies.py](src/rl_autoscaler/policies.py)): the HPA rule as Kubernetes documents it (desired servers = load / (capacity × target), 10% tolerance, 5-minute scale-down window), swept over targets from 40% to 90%. The first weeks also used rules we wrote ourselves (a linear-trend forecast and "same time yesterday"); they are not production autoscalers, so they are no longer baselines, and their code is at [commit 35e922d](https://github.com/lakshdhamija/rl-autoscaler/tree/35e922d).
- Agent ([train.py](src/rl_autoscaler/train.py)): PPO (Stable-Baselines3) picks HPA's target utilization (40% to 90%) every minute, so it decides when to keep spare servers, and HPA turns that into a server count.
- Calibrated servers (`train.CALIBRATED`): each episode draws a boot delay of 0, 1, 2, 4 or 6 minutes, and the agent sees it; 3 and 5 minutes are kept for testing. Requests carry their real cost per minute, so servers serve work (requests × cost) and HPA scales on that CPU-like load, as in production. Huawei Private functions use their own cost; every other trace borrows a stretch of one, training traces from the training functions' training days and test traces from the held-out functions, so no test cost is trained on.
- Validation and test: every design choice (late penalty, tuning, algorithm) is made on the validation apps, on training days only. The test sets are scored once, at the end (`modal_train.py --final`, then `evaluate.py --test`), and every look at them is logged in `results/test-log.tsv`. [evaluate.py](scripts/evaluate.py) compares each run with HPA at the same cost twice: one target for every app, and a target per app, the best on that app's own earlier days, as an operator would tune it. The 95% ranges come from resampling the apps, with the runs summarised by their interquartile mean (Agarwal et al., NeurIPS 2021).
- Training draws each domain (Azure, Huawei) equally often, so the smaller one is not drowned out.
- Misleading history ([train.py](src/rl_autoscaler/train.py), `real_traffic`): optionally, 30% of training episodes change yesterday or last week before the agent sees it (scaled by 0.1x to 5x, or all zero), so the agent learns that history can be wrong. The day it acts on never changes.

## Results so far

In the first week, a "same time yesterday" rule we wrote cut late requests on the 5 Azure held-out apps from 5.47% (Kubernetes rule) to 1.17%, which showed that daily repetition is a signal to learn. Its code, the synthetic traffic generator and the comparison are at [commit 35e922d](https://github.com/lakshdhamija/rl-autoscaler/tree/35e922d).

### PPO (week of 9 Nov)

Plain PPO (learning from scratch) and residual PPO (adjusting "same time yesterday" by -5 to +5 servers) did not beat that rule at equal cost; the best only tied it. Code and results are at [commit 35e922d](https://github.com/lakshdhamija/rl-autoscaler/tree/35e922d).

### RL sets HPA's target (week of 16 Nov)

Kubernetes runs HPA with one fixed target, such as 70%. Here PPO picks the target every minute, and HPA's own rule turns it into a server count. The agent sees the last 10 minutes, yesterday and last week. It is trained on real training days of Azure and both Huawei traces, 5 late penalties × 3 seeds, once on normal history and once with misleading history (`scripts/modal_train.py`). Each run against HPA at the same cost (`python scripts/frontier.py`):

| Test set | Trained on normal history | Trained with misleading history |
|---|---|---|
| Huawei, held-out functions | 15 of 15 runs better, 15% to 57% fewer late requests | 15 of 15, 5% to 60% fewer |
| Huawei, unseen days | 15 of 15, 15% to 36% fewer | 15 of 15, 8% to 40% fewer |
| Azure, unseen days | 15 of 15, 7% to 29% fewer | 15 of 15, 2% to 29% fewer |
| Azure, held-out apps | 8 of 15, from 29% fewer to 33% more | 10 of 15, from 32% fewer to 45% more |

![Cost against late requests: PPO setting HPA's target against HPA with a fixed target](results/frontier-hpa.png)

When history misleads (`python scripts/stress.py`): every test day is replayed with yesterday or last week changed before the agent sees it, to 20% of its load (a holiday), 3x (a launch) or zero (an outage or a metrics gap). The day being served stays real, and HPA, which reads no history, is measured under the same change. Out of 360 cases (6 changes × 4 test sets × 15 runs), RL beats HPA in 208 (58%) when trained on normal history and in 273 (76%) when trained with misleading history, which costs nothing on normal history. The worst case drops from 93% to 64% more late requests than HPA.

Limits:
- 4 of the 5 Azure held-out apps are 2 to 4 times burstier than the typical training app (mean minute-to-minute change over mean load), and Huawei is 414 of the 456 training days. On those apps the agents that run lean lose to HPA, and the agents that keep more spare servers beat it.
- The test changes are of the same kinds as the training changes, at other sizes. Real irregular days are the stronger test.
- The Huawei steadiness check looked at every day, including the unseen days, and dropped one function only for a spike on those days. It is fixed in the next data rebuild.
- Every server serves 600 requests per minute, every request costs the same and every boot takes 3 minutes; the calibrated servers below vary the boot delay and the request cost. HPA in production is checked every 15 seconds, here every minute.

### Traffic it never saw (week of 23 Nov)

The same 30 agents, with no retraining, on the web-server logs; days 1-7 are history, and NASA days 28-34, whose own traffic is missing, are skipped. Each run against HPA at the same cost (`python scripts/new_domains.py`):

| Test set (days) | Trained on normal history | Trained with misleading history |
|---|---|---|
| NASA (48) | 2 of 15 runs better | 1 of 15 |
| NASA, the week after the log gaps (7) | 0 of 15 | 1 of 15 |
| ClarkNet (7) | 4 of 15 | 4 of 15 |

![Cost against late requests on the web-server logs](results/new-domains.png)

Trained only on serverless traffic, the agent does not carry over to web traffic: it mostly loses to HPA, which needs no training. The web logs are 3 to 6 times burstier than the training traffic (mean minute-to-minute change over mean load: NASA 0.311, ClarkNet 0.221; training apps, median 0.048 on Huawei and 0.065 on Azure), partly from counting noise, since their request rates are low and scaled up. The same pattern as the bursty Azure held-out apps: the agent needs varied training traffic.

### Calibrated servers (week of 30 Nov)

The agents retrained on calibrated servers, then each run against HPA at the same cost at every boot delay (`python scripts/calibrated.py`). 29 of the 30 runs finished; one stalled on Modal and was stopped. Runs better than HPA, and the median change in late requests, for the 15 runs trained on normal history:

| Test set | Boot 0 min | Boot 3 min (never trained on) | Boot 6 min |
|---|---|---|---|
| Azure, unseen days | 15 of 15, 21% fewer | 14 of 15, 16% fewer | 14 of 15, 9% fewer |
| Huawei, unseen days | 15 of 15, 9% fewer | 15 of 15, 10% fewer | 12 of 15, 9% fewer |
| Huawei, held-out functions | 15 of 15, 13% fewer | 14 of 15, 10% fewer | 10 of 15, 4% fewer |
| Azure, held-out apps | 14 of 15, 11% fewer | 9 of 15, 2% fewer | 4 of 15, 4% more |

The 14 runs trained with misleading history do about the same or slightly worse ([calibrated.json](results/calibrated.json)).

![Late requests against HPA at the same cost, by boot delay](results/calibrated.png)

Real request cost and slower boots make HPA's job harder: at a 70% target its late requests rise from 2.6-3.4% with instant boots to 5.3-11.9% with 6-minute boots. The agent beats it on unseen days at every boot delay, including the 3 and 5 minutes it never trained on. On the bursty Azure held-out apps its lead shrinks as boots get slower, and HPA is ahead at 5 to 6 minutes: the same gap as before, the agent needs more varied training traffic.

### Rebuilt data and validation (week of 30 Nov)

Plain PPO (9 runs) against HPA with one target for every app, at the same cost, on the validation apps of the rebuilt data ([evaluate-val.json](results/evaluate-val.json)). Change in late requests, interquartile mean and 95% range:

| Validation set | Boot 0 min | Boot 3 min | Boot 6 min |
|---|---|---|---|
| Huawei 2023 | -12.7% (-20.4 to -7.5) | -12.4% (-22.0 to -6.8) | -9.8% (-16.8 to -4.6) |
| Azure | -0.3% (-1.7 to +10.4) | +2.4% (-0.7 to +13.9) | +2.6% (-0.4 to +14.4) |
| Huawei 2025 | +3.5% (-0.3 to +28.5) | +5.1% (+1.5 to +24.8) | +3.8% (-0.3 to +13.0) |

The agent beats HPA on Huawei 2023 at every boot delay. On Azure and Huawei 2025 it does not beat it yet.

## Run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,train]'
pytest
python scripts/frontier.py
python scripts/stress.py
python scripts/new_domains.py
python scripts/calibrated.py
python scripts/evaluate.py results/ppo-rebuild-all results/ppo-rebuild-azure results/ppo-rebuild-huawei
```

To train the PPO agents again: `modal setup`, then `modal run --detach scripts/modal_train.py`, then `modal volume get rl-autoscaler-results ppo-hpa results/ --force`. The result files are in `results/`; the trained models stay on the Modal volume (`stress.py` needs them in `results/ppo-hpa/`). For the calibrated servers: `modal run --detach scripts/modal_train.py --calibrated`, then `modal volume get rl-autoscaler-results ppo-calibrated results/ --force`. For the rebuilt data: `modal run --detach scripts/modal_train.py --rebuild` trains on both domains, on Azure only and on Huawei only (validation scores only), then `modal volume get rl-autoscaler-results ppo-rebuild-all results/ --force` (and `-azure`, `-huawei`). Runs save their progress on the volume every 250,000 steps, so a run Modal restarts continues from its last save.

The processed data is in `data/`. To rebuild it, download the traces into `data/raw/azure2019` and `data/raw/huawei2023` (links in the two scripts), `pip install -e '.[data]'`, and run `python scripts/prepare_azure.py` and `python scripts/prepare_huawei.py`; for the web-server logs, download them into `data/raw` and run `python scripts/prepare_new_domains.py`; for the request cost, download `function_delay_minute.zip` (link in the script) into `data/raw/huawei2023/private-metrics` and run `python scripts/prepare_huawei_cost.py`.

## Plan

- Week of 2 Nov: environment, baselines, real traffic, fitted synthetic traffic, tests (done; code at 35e922d).
- Week of 9 Nov: plain and residual PPO with Stable-Baselines3 on Modal (done; code at 35e922d).
- Week of 16 Nov: Huawei multi-week traces; HPA as the only baseline; PPO that sets HPA's target; training and testing with misleading history (done, results above).
- Week of 23 Nov: web-server logs as test-only traffic; the agents tested on traffic they never saw (done, results above).
- Week of 30 Nov: servers calibrated from measured data, with boot delays of 0 to 6 minutes and real request cost, so HPA scales on CPU as in production; apps picked on training days only, a validation group, Huawei 2025 data and training balanced across datasets (done, results above).
- Then: final tests, report, `SKILL.md`. If RL keeps beating HPA: the same method on KV-cache eviction or quantization choice in LLM serving.
