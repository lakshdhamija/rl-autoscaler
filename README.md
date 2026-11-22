# rl-autoscaler

Can a reinforcement learning (RL) policy keep fewer requests waiting than the Kubernetes autoscaler, at the same cost, by learning when to keep spare servers? Humanitarians AI RL Environments project.

## Problem

Threshold autoscalers, such as the Kubernetes Horizontal Pod Autoscaler (HPA), react to load after it arrives, and new servers take minutes to boot. In real traffic most bursts jump in a single minute, so no policy can react to them in time: the only defence is spare capacity. But many bursts repeat at the same time each day, so a policy can learn when spare capacity pays off.

## Data

Real traffic comes from the [Azure Functions Trace 2019](https://github.com/Azure/AzurePublicDataset) (Shahrad et al., USENIX ATC 2020), licensed [CC-BY 4.0](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). [prepare_azure.py](scripts/prepare_azure.py) sums the HTTP-triggered functions of each app per minute and keeps 19 busy apps that vary (rule in [the metadata](data/azure2019_http_apps.json)); ids are shortened. 14 apps are for training (days 1-10); unseen days 11-14 and 5 held-out apps are for testing.

Multi-week traffic comes from the [Huawei Cloud traces 2023](https://github.com/sir-lab/data-release) (Joosen et al., ACM SoCC 2023), licensed CC BY 4.0. [prepare_huawei.py](scripts/prepare_huawei.py) keeps 34 busy functions by the same rule, plus a check that drops functions with load-test or outage days: 8 from the public trace (26 days) and 26 from the private trace (its longest run of consecutive days, 33). 30% of the functions are held out, and the last 7 days are the unseen days.

Measured on the Azure training days: per-minute noise around 15%, about 24 bursts per app per day, and 72% of bursts peak in their first minute. The synthetic generator ([traffic.py](src/rl_autoscaler/traffic.py)) copies these statistics from one real app per episode (daily shape, noise, burst sizes, lengths, ramps, and how often a burst repeats the next day) and draws new noise and bursts.

## Approach

- `AutoscaleEnv` ([env.py](src/rl_autoscaler/env.py)) is a Gymnasium environment. One step is one minute. The agent adds or removes up to 5 servers (600 requests per minute each); new servers serve after a 3-minute boot delay but are billed at once. Requests not served in the minute they arrive are late; past 2 minutes of queue they are dropped. Each episode is two days: the agent acts on the second and can see the first.
- Observation: the last 10 minutes of load, yesterday's load for the next 10 minutes, running and booting servers, queue size, time of day. With 7 history days (`history_days=7`), also last week's load for the next 10 minutes.
- Reward: minus server cost, minus a penalty per late request.
- Baseline ([policies.py](src/rl_autoscaler/policies.py)): the HPA rule as Kubernetes documents it (desired servers = load / (capacity × target), 10% tolerance, 5-minute scale-down window), swept over targets from 40% to 90%. The first weeks also used rules we wrote ourselves (a linear-trend forecast and "same time yesterday"); they stay in the code to reproduce those results, but they are not baselines any more, because they are not production autoscalers.
- Agents ([train.py](src/rl_autoscaler/train.py)): plain PPO (Stable-Baselines3) learns from scratch and residual PPO adjusts "same time yesterday" by -5 to +5 servers (first weeks); HPA-target PPO picks HPA's target utilization (40% to 90%) every minute, so it decides when to keep spare servers and HPA turns that into a server count.
- Misleading history ([train.py](src/rl_autoscaler/train.py), `real_traffic`): optionally, 30% of training episodes change yesterday or last week before the agent sees it (scaled by 0.1x to 5x, or all zero), so the agent learns that history can be wrong. The day it acts on never changes.

## Results so far

Five held-out apps, 13 test days each (`python scripts/demo.py`):

| Policy | Server-minutes per day | Late requests |
|---|---|---|
| Fixed, sized for the day's peak | 39,445 | 0.07% |
| Threshold (Kubernetes HPA) | 19,986 | 5.47% |
| Linear forecast | 22,858 | 4.63% |
| Same time yesterday | 24,488 | 1.17% |

![A held-out day: capacity under the threshold rule and under "same time yesterday"](results/demo.png)

Spare servers alone do not explain the gap: the threshold rule at a 50% target costs more (27,371 server-minutes per day) and is still late 3.10% of the time. Daily repetition is the signal to learn. In the first weeks the RL policy was measured against "same time yesterday"; from the week of 16 Nov the only baseline is HPA (below).

### PPO (week of 9 Nov)

Plain PPO, and residual PPO that adjusts the "same time yesterday" action by -5 to +5 servers, each at 5 late penalties with 3 seeds, trained on Modal ([train.py](src/rl_autoscaler/train.py), [modal_train.py](scripts/modal_train.py)):

![Cost against late requests for the baselines and the PPO agents](results/frontier.png)

No PPO agent beats "same time yesterday" at equal cost yet; the best, residual PPO at the highest penalty, only ties it.

### RL sets HPA's target (week of 16 Nov)

Kubernetes runs HPA with one fixed target, such as 70%. Here PPO picks the target every minute, and HPA's own rule turns it into a server count. The agent sees the last 10 minutes, yesterday and last week. It is trained on real training days of Azure and both Huawei traces, 5 late penalties × 3 seeds, once on normal history and once with misleading history (`scripts/modal_train.py --batch hpa`). Each run against HPA at the same cost (`python scripts/frontier.py --hpa`):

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
- Every server serves 600 requests per minute, every request costs the same and every boot takes 3 minutes. HPA in production usually scales on CPU, checked every 15 seconds.

## Run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,train]'
pytest
python scripts/demo.py
python scripts/frontier.py
python scripts/frontier.py --hpa
python scripts/stress.py
```

To train the PPO agents again: `modal setup`, then `modal run --detach scripts/modal_train.py --batch hpa` (or `--batch azure`), then `modal volume get rl-autoscaler-results ppo-hpa results/ --force` (or `ppo`). The result files are in `results/`; the trained models stay on the Modal volume (`stress.py` needs them in `results/ppo-hpa/`).

The processed data is in `data/`. To rebuild it, download the traces into `data/raw/azure2019` and `data/raw/huawei2023` (links in the two scripts), `pip install -e '.[data]'`, and run `python scripts/prepare_azure.py` and `python scripts/prepare_huawei.py`.

## Plan

- Week of 2 Nov: environment, baselines, real traffic, fitted synthetic traffic, tests (done).
- Week of 9 Nov: PPO with Stable-Baselines3 on Modal, trained on fitted synthetic and real training days: plain PPO, and residual PPO that corrects "same time yesterday" (done, results above).
- Week of 16 Nov: Huawei multi-week traces; HPA as the only baseline; PPO that sets HPA's target; training and testing with misleading history (done, results above).
- Week of 23 Nov: more varied traffic beyond serverless (web server logs, LLM serving requests) and more apps; training balanced across datasets; a validation group for choosing the late penalty; a bigger held-out set and one whole dataset left out of training. Servers with different capacities and boot delays, and server capacity and request cost from measured data (Huawei's per-minute instance and CPU metrics), so HPA scales on CPU as in production. Which history inputs help: none, yesterday and last week, a longer window, or a model with memory.
- Then: final tests, report, `SKILL.md`. If RL keeps beating HPA: the same method on KV-cache eviction or quantization choice in LLM serving.
