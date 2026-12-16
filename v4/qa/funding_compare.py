"""Verify official USD-M public funding history against local hashes. No credentials.
Offline by default. Use --fetch to populate missing response snapshots only.
"""
from hashlib import sha256
import json
import sys
import time

import requests
from funding_intervals import QA, V4, HOUR, hour, utc, records, table, write_csv

API = "https://fapi.binance.com/fapi/v1/fundingRate"
SNAP = QA / "funding_api"
CHECKS = [
    ("all_04", "", "2026-06-24 04", "2026-06-24 05"),
    ("all_00", "", "2026-06-24 00", "2026-06-24 01"),
    ("all_08", "", "2026-06-24 08", "2026-06-24 09"),
    ("fight", "FIGHTUSDT", "2026-06-23 19", "2026-06-24 13"),
    ("auction", "AUCTIONUSDT", "2026-06-23 19", "2026-06-24 13"),
    ("esports", "ESPORTSUSDT", "2026-06-23 18", "2026-06-24 13"),
    ("cat", "CATUSDT", "2026-07-21 10", "2026-07-23 17"),
    ("zero_g", "0GUSDT", "2026-02-12 00", "2026-02-15 17"),
    ("xec", "1000XECUSDT", "2026-07-13 00", "2026-07-14 01"),
    ("aia", "AIAUSDT", "2025-12-11 00", "2026-01-21 00"),
    ("pump", "PUMPUSDT", "2025-06-19 00", "2025-07-11 00"),
]


def sample(label, symbol, t0, t1, fetch):
    params = dict(startTime=hour(t0)*HOUR, endTime=hour(t1)*HOUR-1, limit=1000)
    if symbol:
        params["symbol"] = symbol
    f = SNAP / f"{label}.json"
    url = requests.Request("GET", API, params=params).prepare().url
    if not f.exists() and fetch:
        SNAP.mkdir(exist_ok=True)
        time.sleep(1.3)
        r = requests.get(API, params=params, timeout=(8, 25))
        r.raise_for_status()
        assert isinstance(r.json(), list)
        f.write_bytes(r.content)
    content = f.read_bytes()
    rows = json.loads(content)
    if len(rows) >= 1000:
        raise ValueError("Potentially truncated response. Split the sampling window.")
    api = {}
    for row in rows:
        s, ms, rate = row["symbol"], int(row["fundingTime"]), float(row["fundingRate"])
        assert not symbol or s == symbol
        assert params["startTime"] <= ms <= params["endTime"]
        assert (s, ms) not in api
        api[(s, ms)] = rate
    return api, url, sha256(content).hexdigest()


def main(fetch):
    inventory = list(table(QA / "funding_sources.csv"))
    checks, detail, differences, counts = [], [], [], []
    exception_rows = list(table(QA / "funding_exceptions.csv"))
    previous = QA / "funding_checks.csv"
    pinned = {r["label"]: (r["url"], r["api_sha256"]) for r in table(previous)} if previous.exists() else {}
    for label, symbol, t0, t1 in CHECKS:
        api, url, digest = sample(label, symbol, t0, t1, fetch)
        if label in pinned and pinned[label] != (url, digest):
            raise ValueError(f"Request or response digest changed: {label}")
        local, periods = {}, {}
        lo, hi = hour(t0), hour(t1)
        months = {utc(h)[:7] for h in range(lo, hi)}
        for row in inventory:
            s = row["sym"]
            if (symbol and s != symbol) or row["month"] not in months:
                continue
            for ms, period, rate in records(V4.parent / row["path"], row["sha256"]):
                if lo <= ms // HOUR < hi:
                    assert (s, ms) not in local
                    local[(s, ms)] = rate
                    periods[(s, ms)] = period
        common = set(local).intersection(api)
        api_only = set(api) - set(local)
        local_only = set(local) - set(api)
        mismatch = {k for k in common if abs(local[k] - api[k]) > 1e-10}
        checks.append((label, symbol or "*", t0, t1, len(api), len(local), len(common), len(api_only),
                       len(local_only), len(mismatch), digest, url))
        for key in sorted(api_only | local_only | mismatch):
            s, ms = key
            differences.append((label, s, ms, api.get(key), local.get(key)))
        if symbol:
            for key in sorted(set(local) | set(api)):
                s, ms = key
                detail.append((label, s, utc(ms // HOUR), ms, periods.get(key), local.get(key), api.get(key)))
        else:
            group = {r["sym"] for r in exception_rows if r["category"] == "declared_long"
                     and r["left_utc"] == "2026-06-24 00:00" and r["left_period"] == "4"}
            api_syms = {s for s, _ in api}
            counts.append((label, len(group), len(group & api_syms)))
    write_csv("funding_checks.csv",
              "label sym lo_utc hi_excl_utc api zip matched api_only zip_only mismatch api_sha256 url", checks)
    write_csv("funding_pairs.csv", "label sym utc actual_ms period_hours local_rate api_rate", detail)
    write_csv("funding_diff.csv", "label sym actual_ms api_rate local_rate", differences)
    write_csv("funding_group.csv", "label declared_4h_gap_symbols api_present", counts)
    for row in checks:
        print(row[:10])
    print(counts)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main("--fetch" in sys.argv)
