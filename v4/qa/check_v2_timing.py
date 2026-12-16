"""Verify event clocks in locally locked market arrays. No future returns or orders are read."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "v2"))
import data as d

COLS = "t sym px amount rate rate_age depth span24 run span4 hour_amt".split()
COHORT = ROOT / "v3" / "cohort.parquet"


def inspect(tag):
    lo, hi = d.PANELS[tag]
    s = d.start(tag)
    folder = d.DATA / tag
    x = pd.read_parquet(folder / "events.parquet", columns=COLS)
    assert not x.sym.isin([d.CASE, *d.INSTR]).any()
    if tag == "test":
        case = pd.read_parquet(folder / "case.parquet", columns=COLS)
        assert case.sym.eq(d.CASE).all()
        x = pd.concat([x, case[case.t >= d.tick("2026-11-28")]], ignore_index=True)
    assert x.t.between(lo, hi - 1).all() and not x.duplicated(["sym", "t"]).any()
    z = x[(x.span24 >= .30) & (x.run >= .25) & (x.span4 >= .08) & (x.hour_amt >= 3e6)]
    target = [tag, "case"] if tag == "test" else [tag]
    locked = pd.read_parquet(COHORT, columns=["sym", "t"], filters=[("tag", "in", target)])
    assert len(locked) == len(z)
    assert pd.MultiIndex.from_frame(locked).equals(
        pd.MultiIndex.from_arrays([z.sym.astype(str), z.t]))
    counts = Counter()
    intervals = Counter()
    for sym, g in x.groupby("sym", observed=True):
        a = np.load(folder / f"{sym}.npy", mmap_mode="r")
        t = g.t.values - s
        assert t.min() >= 11 and t.max() < len(a)
        assert np.array_equal(a[t, d.C], g.px.values)
        assert np.array_equal(a[t, d.Q], g.amount.values)
        q = np.sort(a[t[:, None] - np.arange(12), d.Q], axis=1)[:, 2]
        assert np.array_equal(q, g.depth.values)
        funded = np.flatnonzero(np.isfinite(a[:, d.RATE]))
        prev = np.searchsorted(funded, t, side="right") - 1
        assert (prev >= 0).all()
        stamp = funded[prev]
        assert np.array_equal(a[stamp, d.RATE], g.rate.values)
        assert np.array_equal(t - stamp, g.rate_age.values)
        assert (g.rate_age <= 108).all()
        counts["same_bar_rate_events"] += int((t == stamp).sum())
        use = funded[funded + s >= lo]
        counts["settlements"] += len(use)
        counts["settlements_off_hour"] += int(((use + s) % 12 != 0).sum())
        counts["settlements_no_positive_mark"] += int((~(a[use, d.MARK] > 0)).sum())
        # Each interval is attributed to its last timestamp. A long gap with two equal
        # adjacent intervals on either side is an audit flag, never proof of a missing fee.
        intervals.update(np.diff(funded)[funded[1:] + s >= lo].tolist())
        spans = np.diff(funded)
        for h in (12, 48):
            if len(spans) < 5:
                continue
            one_skip = (np.lib.stride_tricks.sliding_window_view(spans, 5)
                        == np.array([h, h, h * 2, h, h])).all(axis=1)
            counts[f"possible_one_skipped_{h//12}h"] += int((one_skip & (funded[3:-2] + s >= lo)).sum())
    return dict(v2_event_count_with_case=len(x), v3_universe_count=len(z), symbols=x.sym.nunique(),
                midnight_decision_in_v3=int(((z.t + 1) % 288 == 0).sum()),
                adjacent_settlement_hours={h: intervals[h * 12] for h in (1, 2, 4, 8)},
                adjacent_settlements_over_9h=sum(v for k, v in intervals.items() if k > 108),
                **counts)


if __name__ == "__main__":
    if not __debug__ or Path(d.__file__).parent.resolve() != ROOT / "v2":
        raise RuntimeError("Run with Python -B in a fresh process, without -O")
    print(json.dumps({tag: inspect(tag) for tag in d.PANELS}, indent=2))
