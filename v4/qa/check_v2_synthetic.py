"""Standalone v2 source probes with generated arrays only. Assertions describe current behavior,
including known blind spots, not a recommendation to keep every behavior in v4.
Run with python -B v4/qa/check_v2_synthetic.py.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "v2"))
import data as d
import features as f
import ledger as l

for mod in (d, f, l):
    if Path(mod.__file__).parent.resolve() != ROOT / "v2":
        raise RuntimeError("Run this file directly, in a fresh Python process")


def flat(n=620):
    a = np.full((n, 9), 100.)
    a[:, d.Q] = 1_000_000.
    a[:, d.RATE] = np.nan
    return a


def events(pairs):
    frame = pd.DataFrame(pairs, columns=["t", "sym"])
    return frame.assign(px=100., amount=1_000_000., depth=1_000_000., vol288=.09, side=1)


class Probe(unittest.TestCase):
    def test_rolling_run_reaches_beyond_24h(self):
        a = flat()
        a[500, d.RATE] = 0.
        a[100, d.L] = 70.
        a[540, d.H] = 132.
        x = f.features(a, flat(), 0, 550, 551)
        self.assertEqual(list(x.t), [550])
        self.assertAlmostEqual(x.run[0], 100 / 70 - 1, places=6)
        self.assertAlmostEqual(x.up[0], 0., places=6)
        a[100, d.L] = 100.
        self.assertTrue(f.features(a, flat(), 0, 550, 551).empty)

    def test_no_dependence_on_future_kline_and_settlement(self):
        a = flat()
        a[490, d.L] = 70.
        a[540, d.H] = 132.
        a[500, d.RATE] = .01
        a[539:551, d.Q] = np.arange(1, 13) * 100_000.
        x = f.features(a, flat(), 0, 550, 551)
        self.assertEqual(len(x), 1)
        self.assertEqual(x.depth[0], 300_000.)
        self.assertAlmostEqual(x.rate[0], .01)
        a[551:] = 80.
        pd.testing.assert_frame_equal(f.features(a, flat(), 0, 550, 551), x)
        a[500, d.RATE] = np.nan
        self.assertTrue(f.features(a, flat(), 0, 550, 551).empty)

    def test_reservation_and_fixed_end_guard(self):
        x = events([(1, "A"), (15, "A"), (16, "A"), (84, "B"), (85, "C")])
        y, skipped = l.plan(x, (0, 100), 12)
        self.assertEqual(list(y.t), [1, 16, 84])
        self.assertEqual(skipped, {"reserved": 1, "boundary": 1})
        self.assertLess(y.t.max() + 12 + 3, 100)
        self.assertEqual(y.t.max() + 12 + 4, 100)

    def test_cross_section_tie_order_matters(self):
        x = events([(1, str(i)) for i in range(11)])
        y, _ = l.plan(x, (0, 100), 12)
        z, _ = l.plan(x.iloc[::-1], (0, 100), 12)
        self.assertEqual(len(y), 10)
        self.assertEqual(set(y.sym) - set(z.sym), {"0"})

    def test_settlement_at_exit_only(self):
        a = flat()
        a[[120, 132, 133], d.RATE] = [.05, .01, .20]
        a[132, d.MARK] = 121.
        for side in (-1, 1):
            rec, _, _ = l.trade(a, flat(), 120, 12, 1., side, False)
            self.assertFalse(rec["bad_rate"])
            self.assertAlmostEqual(rec["funding"], -side * 1.21)

    def test_9h_guard_misses_a_skipped_hourly_rate(self):
        a = flat()
        a[[108, 120, 144, 156], d.RATE] = .01
        rec, _, _ = l.trade(a, flat(), 120, 24, 1., 1, False)
        self.assertFalse(rec["bad_rate"])
        self.assertAlmostEqual(rec["funding"], -1.)
        a = flat()
        a[12, d.RATE] = .01
        rec, _, _ = l.trade(a, flat(), 120, 1, 1., 1, False)
        self.assertTrue(rec["bad_rate"])

    def test_settlement_duplicates(self):
        bins, rates = d.settlements([12, 12, 24], [0., -.01, .02])
        np.testing.assert_array_equal(bins, [12, 24])
        np.testing.assert_allclose(rates, [-.01, .02])
        with self.assertRaises(ValueError):
            d.settlements([12, 12], [.01, -.01])

    def test_stop_closes_after_delay_and_is_symmetric(self):
        a = flat()
        a[120, d.RATE] = 0.
        a[125, d.H] = 190.
        a[128, d.C] = a[128, d.H] = 120.
        for side in (-1, 1):
            for shock in (False, True):
                rec, increments, _ = l.trade(a, flat(), 120, 18, 1., side, shock)
                self.assertTrue(rec["early"])
                self.assertEqual(len(increments) - 1, 8 + 2 + shock)

    def test_nonfill_and_gap_differ(self):
        a = flat()
        a[120, d.RATE] = 0.
        a[121, d.Q] = 0.
        rec, _, _ = l.trade(a, flat(), 120, 12, 1., 1, False)
        self.assertTrue(rec["gap"] and rec["anomaly"])
        self.assertGreater(rec["penalty"], 0.)
        a[120, d.Q] = 0.
        self.assertIsNone(l.trade(a, flat(), 120, 12, 1., 1, False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
