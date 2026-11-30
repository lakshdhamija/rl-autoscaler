"""Requests-per-minute traces from outside serverless, used ONLY as test domains (the agents never train on them).

  nasa:      NASA Kennedy Space Center web server, 1 Jul - 31 Aug 1995, local time. The log has no requests from
             28 Jul 13:33 to 31 Jul 23:59 and from 1 Aug 14:52 to 3 Aug 04:36 (the server was shut down for a
             hurricane), so the week after them has real misleading history.
  clarknet:  ClarkNet web server (an internet provider in Baltimore), 28 Aug - 10 Sep 1995, local time.

Rule: a trace is kept only if it averages at least 16 requests per minute. Below that, counting noise alone
(about 1/sqrt(mean) per minute) passes 25%, and scaling the trace to a 50-server cluster would turn that noise
into bursts no real service of that size has. This drops the Saskatchewan web server log (7.8 per minute).

Not used yet: BurstGPT v2.0 (LLM requests to an Azure OpenAI service, Wang et al., KDD 2025, CC BY 4.0). Its busiest
log, ChatGPT API requests (27.6 per minute), has an almost empty first week, so its history cannot size a cluster,
3 weeks with no requests (days 93-113) and days from 0 to over 100,000 requests; it needs its own handling.

Download the logs from https://ita.ee.lbl.gov/html/traces.html into data/raw, then: python scripts/prepare_new_domains.py
Writes data/<name>.csv.gz and data/<name>.json. Each trace is one test app: days 1-7 are history (and size the
cluster, as the training days do for held-out apps), days 8 to the end are tested.
"""

import gzip
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
CLF_TIME = re.compile(rb"\[(\d{2})/(\w{3})/(\d{4}):(\d{2}):(\d{2}):\d{2} [-+]\d{4}\]")
MIN_MEAN = 16
ITA = "Internet Traffic Archive, https://ita.ee.lbl.gov/html/traces.html (freely redistributable)"
SOURCES = {
    "nasa1995_http": {"files": ["nasa-http/NASA_access_log_Jul95.gz", "nasa-http/NASA_access_log_Aug95.gz"],
                      "start": date(1995, 7, 1), "source": ITA, "license": "freely redistributable (ITA archive)",
                      "content": "HTTP requests per minute, NASA Kennedy Space Center WWW server, 1 Jul - 31 Aug 1995, "
                                 "local time (-0400); no requests logged from 28 Jul 13:33 to 31 Jul 23:59, nor from 1 Aug 14:52 to 3 Aug 04:36 "
                                 "(server shut down for a hurricane)", "gap_days": [28, 29, 30, 31, 32, 33, 34]},
    "clarknet1995_http": {"files": ["clarknet-http/clarknet_access_log_Aug28.gz", "clarknet-http/clarknet_access_log_Sep4.gz"],
                          "start": date(1995, 8, 28), "source": ITA, "license": "freely redistributable (ITA archive)",
                          "content": "HTTP requests per minute, ClarkNet WWW server (Baltimore), 28 Aug - 10 Sep 1995, local time (-0400)"},
}


def clf_minutes(files, start):
    """Count Common Log Format requests per local minute; minute 0 = 00:00 on the start date."""
    counts = np.zeros(400 * 1440)
    lines = matched = 0
    for f in files:
        with gzip.open(RAW / f, "rb") as fh:
            for line in fh:
                lines += 1
                m = CLF_TIME.search(line)
                if not m:
                    continue
                d, mon, y, hh, mm = m.groups()
                day = (date(int(y), MONTHS[mon.decode()], int(d)) - start).days
                counts[day * 1440 + int(hh) * 60 + int(mm)] += 1
                matched += 1
    assert counts.sum() == matched and matched > 0.99 * lines, (matched, lines)  # nearly every line has a time
    return counts


def write(name, counts, meta):
    days = int(np.flatnonzero(counts).max() // 1440) + 1  # through the last day with a request
    x = np.zeros(days * 1440)
    x[:min(len(counts), len(x))] = counts[:len(x)]  # a trace that stops before midnight ends in zeros
    mean = x.mean()
    assert mean >= MIN_MEAN, f"{name}: {mean:.1f} requests per minute is under the {MIN_MEAN} rule"
    out = Path("data") / name
    pd.DataFrame({name: x}).rename_axis("minute").to_csv(out.with_suffix(".csv.gz"), float_format="%.0f")
    meta = {**meta, "content": meta["content"] + f"; {days} days, mean {mean:.1f} requests per minute",
            "selection": f"test only (never trained on); kept because the mean is at least {MIN_MEAN} requests per minute",
            "train_apps": [], "test_apps": [name], "train_days": [1, 7], "test_days": [8, days]}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{name}: {days} days, mean {mean:.1f} requests per minute -> {out}.csv.gz")


def main():
    for name, s in SOURCES.items():
        write(name, clf_minutes(s["files"], s["start"]),
              {k: s[k] for k in ("source", "license", "content", "gap_days") if k in s})


if __name__ == "__main__":
    main()
