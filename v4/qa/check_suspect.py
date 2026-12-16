"""Test diagnostic exposure windows against raw timestamps, without reading strategy results."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

QA = Path(__file__).resolve().parent
V4 = QA.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(V4))
for directory in ("data", "output", "models", "recent"):
    if not (V4 / directory).is_dir():
        raise FileNotFoundError("Run after v4 environment setup")
import controls as ctl


def verify():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    frame = pd.read_csv(QA / "funding_suspect.csv")
    assert frame.duplicated(["sym", "t"]).sum() == 0
    assert np.array_equal(pd.to_datetime(frame.utc).to_numpy(), ctl.date(frame.t).to_numpy())
    marks = ctl.suspected_windows()
    assert set(marks) == set(frame.sym)
    for s, rows in frame.groupby("sym"):
        np.testing.assert_array_equal(np.sort(rows.t.to_numpy()), marks[s])
    clock = {"S": np.array([-30, 2])}
    cases = pd.DataFrame({"sym": ["S", "S", "S", "S", "S", "B"],
                          "enter": [-31, -30, 1, 2, -12, -31],
                          "leave": [-30, -29, 2, 4, -1, 3],
                          "nominal": [17, 19, 23, 31, 37, 41], "pnl": 0})
    assert ctl.worst(cases, clock)["suspected"] == 2
    assert np.isclose(ctl.worst(cases, clock)["gap_floor"] * ctl.ledger.CASH, -17 - 23)
    # Use the locked recent arrays and no real trades. Old data does not have history prices.
    counts = {"suspect_slots": len(frame), "symbols": len(marks), "unique_clocks": frame.t.nunique(),
              "before_2024_07": int((frame.t < 0).sum()), "not_in_price_universe": 0,
              "recent_checked": 0, "recent_no_quote": 0, "recent_still_has_rate": 0}
    for (tag, (lo, hi)) in ctl.old.PANELS.items():
        available = set(ctl.old.names(tag))
        for s, group in frame.loc[frame.t.between(lo, hi - 1)].groupby("sym"):
            if s not in available:
                counts["not_in_price_universe"] += len(group)
                continue
            ix = group.t.to_numpy() - ctl.old.start(tag)
            bars = ctl.old.bars(tag, s)
            counts["recent_checked"] += len(ix)
            counts["recent_no_quote"] += int(np.count_nonzero(~(bars[ix, ctl.Q] > 0)))
            counts["recent_still_has_rate"] += int(np.count_nonzero(np.isfinite(bars[ix, ctl.RATE])))
    assert counts["recent_still_has_rate"] == 0
    more = pd.read_csv(QA / "funding_exceptions.csv")
    gaps = []
    for row in more[(more.gap_hours > 9) & (more.left_utc >= "2024-07-01")].itertuples(index=False):
        intervals = []
        for tag, (lo, hi) in ctl.old.PANELS.items():
            i = max(lo, ctl.tick(row.left_utc)+1)
            j = min(hi, ctl.tick(row.right_utc))
            if i >= j or row.sym not in ctl.old.names(tag):
                continue
            q = ctl.old.bars(tag, row.sym)[i-ctl.old.start(tag):j-ctl.old.start(tag), ctl.Q]
            intervals.extend((np.flatnonzero(q > 0) + i).tolist())
        gaps.append(dict(sym=row.sym, left=row.left_utc, right=row.right_utc, gap_hours=row.gap_hours,
                         active_5m_bars=len(intervals)))
    counts["recent_over_9h"] = gaps
    return counts


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
