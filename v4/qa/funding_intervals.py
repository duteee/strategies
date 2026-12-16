"""Inspect local market archives only. Print aggregate anomalies and write auditable detail under qa/.
Historical classification uses adjacent records on both sides. Do not feed this into a model.
"""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
import sys
from zipfile import ZipFile

QA = Path(__file__).resolve().parent
V4 = QA.parent
V2 = V4.parent / "v2"
HISTORY = V4 / "history"
sys.dont_write_bytecode = True
sys.path.insert(0, str(V2))
from supplement import path, CACHE

HOUR = 3600000
MIN = 60000


def hour(d):
    return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp()) // 3600


def utc(h):
    return datetime.fromtimestamp(h * 3600, timezone.utc).strftime("%Y-%m-%d %H:%M")


def table(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def inventory():
    seen = {}
    for row in table(HISTORY / "manifest.csv"):
        if row["field"] == "fundingRate" and row["status"] == "ok":
            s, m = row["sym"], row["month"]
            seen[(s, m)] = (HISTORY / "raw" / "fundingRate" / f"{s}-{m}.zip", row["sha256"])
    for row in table(HISTORY / "api_manifest.csv"):
        if row["status"] == "ok":
            s, m = row["sym"], row["month"]
            assert (s, m) not in seen
            seen[(s, m)] = (HISTORY / "api" / "fundingRate" / f"{s}-{m}.json", row["sha256"])
    for tag in ("init", "train", "valid", "test"):
        for row in table(V2 / "data" / tag / "inputs.csv"):
            s, m, source = row["sym"], row["period"], row["source"]
            if source == "fundingRate":
                p = path(s, m, "fundingRate")
            elif m == "snapshot" and source == "rates":
                m = "2026-12"
                p = CACHE / "funding" / f"{s}.json"
            elif m == "2026-12" and source == "api":
                p = V2 / "december" / "funding" / f"{s}.json"
            else:
                continue
            item = p, row["sha256"]
            assert seen.setdefault((s, m), item) == item
    return seen


def records(p, checksum):
    x = p.read_bytes()
    if sha256(x).hexdigest() != checksum:
        raise ValueError(f"Input checksum differs: {p.name}")
    if p.suffix == ".json":
        for event in json.loads(x):
            yield int(event["fundingTime"]), None, float(event["fundingRate"])
    else:
        with ZipFile(BytesIO(x)) as archive:
            with TextIOWrapper(archive.open(archive.namelist()[0]), encoding="utf-8-sig") as stream:
                reader = csv.reader(stream)
                header = next(reader)
                assert header[:3] == ["calc_time", "funding_interval_hours", "last_funding_rate"], (p, header)
                for ts, spacing, value, *_ in reader:
                    yield int(ts), int(spacing), float(value)


def write_csv(file, names, entries):
    with (QA / file).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(names.split())
        writer.writerows(entries)


def main():
    sources = inventory()
    expected = {(r["sym"],r["month"]) for r in table(HISTORY / "catalog.csv")
                if r["field"] == "fundingRate"}
    if expected - sources.keys() or max(m for s,m in expected) != "2024-06":
        raise RuntimeError("Historic inventory incomplete. No final audit files written.")
    totals, types, schedule, findings = Counter(), Counter(), Counter(), []
    suspect = []
    byrates = defaultdict(dict)
    manifests = []
    lower, upper = hour("2021-01-01"), hour("2026-12-14")
    origin, december = hour("2024-07-01"), hour("2026-12-01")
    for (s, m), (p, checksum) in sorted(sources.items()):
        rates = byrates[s]
        totals["files" + p.suffix] += 1
        count = 0
        for ms, period, value in records(p, checksum):
            h = ms // HOUR
            if not lower <= h < upper or (m == "2026-12" and h < december):
                continue
            if ms % HOUR >= MIN:
                totals["at_least_1m_after_top_of_hour"] += 1
            if ms % HOUR >= 300000:
                totals["outside_first_5m"] += 1
                continue
            count += 1
            if h in rates:
                totals["duplicate_hour"] += 1
                if value != 0 and rates[h][1] != 0:
                    raise ValueError(f"Multiple competing nonzero rates: {s} {utc(h)}")
                if value == 0:
                    continue
            rates[h] = period, value
        manifests.append((s, m, p.relative_to(V4.parent).as_posix(), checksum, count))
    for s, rates in sorted(byrates.items()):
        hours = sorted(rates)
        totals["settlements"] += len(hours)
        for i, h in enumerate(hours[1:], start=1):
            prev = hours[i-1]
            gap = h - prev
            pl, pr = rates[prev][0], rates[h][0]
            schedule[gap] += 1
            if pl is None or pr is None:
                if i >= 3 and len(hours) > i + 2:
                    left = prev - hours[i - 2]
                    right = hours[i + 1] - h
                    if left == right == hours[i-2] - hours[i-3] == hours[i+2] - hours[i+1] and left < gap:
                        kind = "api_neighbor_gap"
                    else:
                        kind = "api_no_declared_period"
                else:
                    kind = "api_no_declared_period"
            elif pl != pr:
                kind = "period_change" if gap <= max(pl, pr) else "long_transition"
            elif gap == pl:
                kind = "unchanged"
            elif gap > pl:
                kind = "declared_long"
            else:
                kind = "declared_short"
            types[kind] += 1
            if kind not in ("unchanged", "api_no_declared_period") or gap > 9:
                findings.append((s, utc(prev), utc(h), gap, pl, pr, kind))
            if kind == "declared_long" and 0 < pl < gap <= 9:
                for due in range(prev+pl, h, pl):
                    assert due not in rates
                    suspect.append((s, (due-origin)*12, utc(due), pl, utc(prev), utc(h), gap))
    write_csv("funding_sources.csv", "sym month path sha256 row_count", manifests)
    write_csv("funding_exceptions.csv", "sym left_utc right_utc gap_hours left_period right_period category", findings)
    write_csv("funding_suspect.csv", "sym t utc period_hours left_utc right_utc gap_hours", suspect)
    summary = {"scope": "2021-01-01 through 2026-12-13 UTC, existing listed sources only",
               "symbols_in_inventory": len(byrates), "totals": dict(totals),
               "suspect_slots_up_to_9h": len(suspect),
               "types": dict(types), "gaps_hours": dict(sorted(schedule.items()))}
    (QA / "funding_scan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
