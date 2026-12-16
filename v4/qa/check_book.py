"""V4 synthetic clock tests. Uses no saved forecasts, model files, trade records or actual returns."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_stages import flat
import book
import learn
import targets as tar

D = book.DAY
LEFT, RIGHT = -4 * D, 0


def scores():
    return pd.DataFrame(dict(sym=["Z", "A", "A", "A", "C", "D"],
                             t=np.array([12, 12, D+14, D+15, 3*D-4, 3*D-3]) + LEFT,
                             fold=["x", "y", "y", "y", "x", "x"], stage=1, px=100.,
                             depth=1.e5, amount=1.e6, vol288=.1, L=[.1, -.5, .4, .3, .2, .1]))


class Policy:
    def __init__(self, model_file):
        self.h = int(Path(model_file).stem.split("_")[-1])

    def predict(self, x, **kw):
        # Positive sides exit on the second checkpoint, negative sides on the first.
        return np.where((x[:, -1] > 0) & (self.h < 72), 1., -1.)


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.assets = {s: flat(-LEFT) for s in ["A", "Z", "C", "D", "BTCUSDT"]}
        patches = [patch.object(book, "WINS", {"external": (LEFT, RIGHT)}),
                   patch.object(book, "start", return_value=LEFT),
                   patch.object(book, "bars", side_effect=lambda _, s: self.assets[s]),
                   patch.object(book.np, "load", return_value=np.zeros(13)),
                   patch.object(book.lgb, "Booster", Policy)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_negative_plan_replay_and_side_reversal(self):
        z, info = book.plan(scores(), "L", "external")
        self.assertEqual(info["boundary"], 1)
        self.assertEqual(info["reserved"], 1)
        self.assertEqual(list(z.sym), ["A", "Z", "A", "C"])
        self.assertEqual(list(z.t - LEFT), [12, 12, D+15, 3*D-4])
        for shock in (False, True):
            trades, curve, misses = book.replay(z, "external", "L", shock)
            self.assertFalse(misses)
            self.assertTrue((trades.enter == trades.t+2+int(shock)).all())
            self.assertTrue((trades.leave - trades.enter == np.where(trades.side > 0, 72, 36)).all())
            if not shock:
                self.assertTrue((trades.reverse_exit - trades.enter ==
                                 np.where(trades.side > 0, 36, 72)).all())
            self.assertEqual(len(curve), -LEFT)
            self.assertTrue((trades.leave < RIGHT).all())
            self.assertEqual(len(book.ledger.daily(curve)), 4)
            self.assertFalse(np.isinf(book.ledger.BAND))

    def test_paid_funding_in_state_excludes_entry(self):
        a = self.assets["A"]
        a[:, book.RATE] = np.nan
        a[[120, 132, 156, 157], book.RATE] = [.009, .005, -.002, .08]
        a[[132, 156], book.MARK] = [110., 90.]
        for side in (1, -1):
            v = tar.state(a, np.array([120]), np.array([156]), side)
            self.assertAlmostEqual(v[0, -2], -side * (110 * .005 - 90 * .002) / 100.)

    def test_prior_barrier_wins_and_stop_eligibility_matches_state(self):
        a = self.assets["Z"]
        z, _ = book.plan(scores(), "L", "external")
        entry = 12 + 2
        for k in [36-3, 36-2, 36-1, 36, 36+1, 72-2, 72-1]:
            a[:, book.C] = 100.
            a[entry+k, book.C] = 84.
            _, details = tar.price_block(a, np.array([12]), True)
            for h in tar.DECISIONS:
                self.assertEqual(bool(details[0][h][1][0]), k + 2 > h)
            for shock in (False, True):
                life = book.choose_life(z, "external", "L", shock)
                self.assertEqual(life[1], min(k+2, 72))

    def test_state_only_uses_entry_through_decision(self):
        a = self.assets["A"]
        i = np.array([122])
        for shock in (False, True):
            for h in tar.DECISIONS:
                d = i + h - 2 - shock
                ref = tar.state(a, i, d, 1)
                b = a.copy()
                b[d[0]+1:] *= .5
                b[d[0]+1:, book.RATE] = .1
                np.testing.assert_array_equal(tar.state(b, i, d, 1), ref)

    def test_threshold_estimated_from_calibration_only(self):
        cal = pd.DataFrame({k: np.arange(101)/100. for k in learn.PCTS})
        sample = pd.DataFrame({k: [.85, .9, .91, 1.e6, np.nan] for k in learn.PCTS})
        cuts = learn.apply_thresholds(sample, cal)
        self.assertEqual(cuts, learn.PCTS)
        np.testing.assert_array_equal(sample.H, [0., 0., -.91, -1.e6, 0.])
        np.testing.assert_array_equal(sample.I, [0., .9, .91, 1.e6, 0.])
        np.testing.assert_array_equal(sample.K, sample.G)
        np.testing.assert_array_equal(sample.L, sample.G)

    def test_q_increment_agrees_with_truncated_cashflows(self):
        a = self.assets["A"]
        a[:, book.VW] += np.arange(len(a)) * .002
        a[:, book.MARK] = 114.
        t = np.array([110, 142])
        _, details = tar.price_block(a, t, True)
        for side, group in zip((1, -1), details):
            for h, u in zip(tar.DECISIONS, (*tar.DECISIONS[1:], D)):
                state, ready, inc, ratio = group[h]
                self.assertTrue(ready.all())
                for row, j in enumerate(t + 2):
                    p, q = a[j+h, book.VW], a[j+u, book.VW]
                    carry = np.nansum(a[j+h+1:j+u+1, book.MARK] * a[j+h+1:j+u+1, book.RATE])
                    self.assertAlmostEqual(inc[row], (side*(q-p-carry) - tar.COST*(q-p))/p)
                    self.assertAlmostEqual(ratio[row], q/p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
