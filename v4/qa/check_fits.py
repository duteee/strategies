"""Trace actual training, calibration and prediction memberships from key columns and metadata only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

V4 = Path(__file__).resolve().parents[1]
DATA = V4 / "data"
BASE = pd.Timestamp("2024-07-01")
DAY = 288
CAL = 60 * DAY
FOLDS = [
    ("history", "jan22", "2022-01-01", "2022-07-01"),
    ("history", "jul22", "2022-07-01", "2023-01-01"),
    ("history", "jan23", "2023-01-01", "2023-07-01"),
    ("history", "jul23", "2023-07-01", "2024-01-01"),
    ("history", "jan24", "2024-01-01", "2024-07-01"),
    ("recent", "jul25", "2025-07-01", "2025-10-01"),
    ("recent", "oct25", "2025-10-01", "2026-01-01"),
    ("recent", "frozen", "2026-01-01", "2026-12-14"),
]


def read_keys(path):
    return pd.read_parquet(path, columns=["sym", "t"])


def check():
    stats = []
    for src in ("history", "recent"):
        path = DATA / f"{src}_events.parquet"
        events = read_keys(path)
        events = events.loc[events.sym != "FIGHTUSDT"].reset_index(drop=True)
        assert events.t.is_monotonic_increasing and not events.duplicated(["sym", "t"]).any()
        names = pq.read_schema(path).names
        features = [k for k in names if k not in ("sym", "stage", "t", "px")]
        assert not set(features).intersection("ret ret4 top bottom netlong netshort funding".split())
        labels = read_keys(DATA / f"{src}_development.parquet")
        pd.testing.assert_frame_equal(labels, events.iloc[:len(labels)])
        last = None
        for source, fold, left, right in FOLDS:
            if source != src:
                continue
            folder = V4 / "models" / fold
            meta = json.loads((folder / "design.json").read_text(encoding="utf-8"))
            lo, hi = ((pd.Timestamp(utc)-BASE).days*DAY for utc in (left, right))
            assert last is None or lo == last
            last = hi
            split = lo - CAL
            assert (meta["fold"], meta["source"], meta["first"], meta["last"], meta["split"]) == (
                fold, src, lo, hi, split)
            assert meta["cols"] == features
            assert all(v >= 0 and np.isfinite(v) for v in meta["cut"].values())
            assert set(meta["cut"]) == set("EFGHIJ")
            fill = np.load(folder / "fill.npy", allow_pickle=False)
            assert np.isfinite(fill).all() and len(fill) == len(features)
            for h in (36, 72, 144):
                fill = np.load(folder / f"exit_{h}_fill.npy", allow_pickle=False)
                assert np.isfinite(fill).all() and len(fill) == 13
            train = events[events.t + DAY + 3 <= split - DAY]
            pd.testing.assert_frame_equal(train, labels.iloc[:len(train)])
            assert meta["n"] + meta["unknown"] == len(train)
            assert meta["last_label"] == int(train.t.max()) + DAY + 3 <= split - DAY
            assert meta["cal"] == ((events.t >= split) & (events.t < lo)).sum()
            expected = events.loc[(events.t >= lo) & (events.t < hi)].reset_index(drop=True)
            actual = read_keys(DATA / f"{fold}_scores.parquet").reset_index(drop=True)
            assert meta["score"] == len(actual)
            pd.testing.assert_frame_equal(actual, expected)
            stats.append(dict(fold=fold, feature_count=len(features), training=meta["n"],
                              incomplete_labels=meta["unknown"], embargo_bars=split-meta["last_label"],
                              calibration=meta["cal"], scored=len(actual)))
    return stats


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    print(json.dumps(check(), indent=2))
