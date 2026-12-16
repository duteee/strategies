"""Small availability probe only. No event sample is requested."""
from sources import *
import csv
import io
import zipfile
from collections import Counter


def main():
    get = Get(2)
    rows = []
    for sym in ("BTCUSDT", "ETHUSDT", "DOGEUSDT", FIGHT):
        day, url, h = first(get, sym)
        rows.append((sym, "first", day, url, h))
        for date in (("2021-07-01", "2022-12-31", "2023-01-01", "2024-06-30", "2025-11-10",
                      "2026-12-13") if sym == "BTCUSDT" else ("2026-12-13",)):
            p = INDEX / "probe" / f"{sym}-{date}.xml"
            keys, url, digest_raw = indexed(get, key(sym, date), p, 2)
            rows.append((sym, date, int(key(sym, date) in keys), url, digest_raw))
    with (ROOT / "probe.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sym", "probe", "first_day_or_exists", "url", "index_sha256"])
        w.writerows(rows)
    print([r[:3] for r in rows], flush=True)
    p = INDEX / "probe" / "BTCUSDT-bookDepth-2023-01-01.zip"
    if not p.is_file():
        safe_write(p, get(link("BTCUSDT", "2023-01-01")))
    with zipfile.ZipFile(p) as arc:
        with io.TextIOWrapper(arc.open(arc.namelist()[0]), encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            print(next(reader))
            x = list(reader)
            print(x[:1], x[-1:], len(x), Counter(r[1] for r in x))


if __name__ == "__main__":
    main()
