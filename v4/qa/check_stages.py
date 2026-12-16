"""Check v4 extraction and V2 reservation clocks with generated, non-financial test arrays."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4))
sys.dont_write_bytecode = True
for directory in ("data", "output", "models", "recent"):
    if not (V4 / directory).is_dir():
        raise FileNotFoundError("Run after v4 environment setup, no files will be created here.")
import stages as s
import ledger


def flat(n=1024):
    a = np.full((n, 11), 100.)
    a[:, s.Q] = 100_000.
    a[:, s.RATE] = np.nan
    a[::48, s.RATE] = .00005
    a[:, s.B] = 50_000.
    a[:, s.N] = 500.
    return a


def path():
    a = flat()
    for k, price in [(420, 122.), (421, 132.), (422, 120.), (430, 124.), (440, 109.)]:
        a[k:, :4] = price
        a[k, s.Q] *= 10.
    return a


def rows(a, b, offset=0):
    chosen = s.detect(a, b)
    if not chosen:
        return pd.DataFrame()
    x = s.feature_rows(a, b, chosen, offset, "Z")
    return x.sort_values("t").reset_index(drop=True)


class Clock(unittest.TestCase):
    def test_trailing_scipy_bounds(self):
        a = np.random.default_rng(37).normal(size=1000)
        for k in [1, 3, 6, 12, 36, 78, 288, 289]:
            expected = pd.Series(a).rolling(k)
            np.testing.assert_allclose(s.low(a, k), expected.min().values)
            np.testing.assert_allclose(s.high(a, k), expected.max().values)
            np.testing.assert_allclose(s.total(a, k), expected.sum().values, atol=1e-10)

    def test_earliest_and_refractory(self):
        a = path()
        b = flat()
        x = rows(a, b)
        self.assertEqual(list(x.t), [420, 421, 430, 440])
        self.assertEqual(list(x.stage), [0, 1, 2, 3])
        self.assertEqual(list(x.age_launch), [576, 1, 9, 19])
        self.assertEqual(s.spaced(np.array([0, 1, 47, 48, 55, 96])).tolist(), [0, 48, 96])
        self.assertFalse(s.detect(a[:420], b[:420]))
        self.assertFalse(s.detect(a[:288], b[:288]))

    def test_future_change_or_truncation(self):
        a = path()
        b = flat()
        x = rows(a, b)
        for t in x.t:
            ref = x[x.t <= t].copy()
            pd.testing.assert_frame_equal(rows(a[:t+1], b[:t+1]), ref)
            u, v = a.copy(), b.copy()
            u[t+1:] *= .8
            v[t+1:] *= 1.1
            u[t+1:, s.RATE] = .05
            y = rows(u, v)
            pd.testing.assert_frame_equal(y[y.t <= t], ref)

    def test_clock_under_negative_offset(self):
        a = path()
        b = flat()
        x = rows(a, b)
        y = rows(a, b, -2000)
        np.testing.assert_array_equal(x.t, y.t + 2000)
        np.testing.assert_allclose(np.sin((y.t+1)*2*np.pi/96), y.candle_phase_sin, atol=1.e-6)
        cols = ["t", "candle_phase_sin", "candle_phase_cos"]
        pd.testing.assert_frame_equal(x.drop(columns=cols), y.drop(columns=cols))
        # Exposes v2's original negative sentinel, implying a required shift for v4.
        rejected, skips = ledger.plan(y, (-2000, -1000), 48)
        accepted, _ = ledger.plan(x, (0, 1000), 48)
        self.assertTrue(rejected.empty)
        self.assertEqual(skips["reserved"], 4)
        self.assertEqual(len(accepted), 1)

    def test_recent_funding_req(self):
        a = path()
        b = flat()
        a[:, s.RATE] = np.nan
        a[421, s.RATE] = .02
        x = rows(a, b)
        self.assertEqual(x.t.min(), 421)
        self.assertEqual(x.fee_age.iloc[0], 0)
        self.assertAlmostEqual(x.last_rate.iloc[0], .02)
        a[421, s.RATE] = np.nan
        a[312, s.RATE] = .01
        self.assertEqual(rows(a, b).t.tolist(), [420])

    def test_price_gap_and_empty_volume(self):
        for col, value in [(s.C, np.nan), (s.Q, 0.)]:
            a = path()
            a[417, col] = value
            x = rows(a[:422], flat()[:422])
            self.assertTrue(x.empty)


if __name__ == "__main__":
    unittest.main(verbosity=2)
