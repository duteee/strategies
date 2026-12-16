"""Synthetic, deterministic tests. No strategy returns, market archives or network required."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import norm

import data
import market


class MarketCalendar(unittest.TestCase):
    def setUp(self):
        self.alts = [f"ALT{i}USDT" for i in range(10)]
        self.panels = {}
        n = data.DAY
        self.day = n
        self.realized = np.array([.05, -.12, 0., .07, -.27, .16, .02, -.04, .15, .01])
        for i, s in enumerate([*self.alts, *data.INSTR]):
            a = np.full((4*n, 9), np.nan)
            a[:, :4] = 100.
            a[:, data.Q] = 10_000.
            # The previous day ranks ALT0 to ALT9. The new day has a different order.
            if s in self.alts:
                a[0, data.O] = 100/(1+(i-5)*.01)
                move = self.realized[i]
            else:
                move = .02 if s == "BTCUSDT" else -.03
            a[n:2*n, data.C] = 100*(1+move)
            a[:, data.H] = np.maximum(a[:, data.O], a[:, data.C])
            a[:, data.L] = np.minimum(a[:, data.O], a[:, data.C])
            self.panels[s] = a

    def run_build(self, tag="test"):
        # The absent names must never reach bars(). Deliberately scramble the order.
        names = [*reversed(self.panels), "FIGHTUSDT", "AAPLUSDT", "BTCUSDC"]
        n = self.day
        windows = {"test": (n, 4*n), "early": (n, 3*n), "qlib": (3*n, 4*n)}
        with (patch.dict(data.WINDOWS, windows),
              patch.object(data, "start", return_value=0),
              patch.object(data, "names", return_value=names),
              patch.object(data, "bars", side_effect=lambda _, s: self.panels[s])):
            return market.build(tag)

    def test_utc_prewindow_and_subwindow_alignment(self):
        df = self.run_build()
        self.assertTrue(df.index.equals(pd.date_range(data.date(self.day), periods=3)))
        self.assertTrue(df.usable.all())
        pd.testing.assert_frame_equal(self.run_build("early"), df.iloc[:2])
        pd.testing.assert_frame_equal(self.run_build("qlib"), df.iloc[2:])
        row = df.iloc[0]
        self.assertEqual((row.alt_count, row.per_tail), (10, 2))
        self.assertAlmostEqual(row.btc, .02)
        self.assertAlmostEqual(row.eth_minus_btc, -.05)
        self.assertAlmostEqual(row.alt_minus_btc, self.realized.mean()-.02)
        self.assertAlmostEqual(row.momentum, self.realized[-2:].mean()-self.realized[:2].mean())

    def test_selection_never_sees_current_volume_or_future_bars(self):
        day = self.day
        original = self.run_build().iloc[0]
        for s in self.alts:
            self.panels[s][day:2*day, data.Q] = 1.0
            self.panels[s][2*day:, :5] = np.nan
        changed = self.run_build()
        pd.testing.assert_series_equal(original, changed.iloc[0])
        self.assertEqual(changed.alt_count.iloc[1], 0)
        self.assertFalse(changed.usable.iloc[1])

    def test_previous_missing_observation_and_low_volume_are_ineligible(self):
        day = self.day
        self.panels["ALT3USDT"][21, data.L] = np.nan
        self.panels["ALT0USDT"][day-1, data.Q] = 0.
        self.panels["ALT9USDT"][:day, data.Q] = 100.
        row = self.run_build().iloc[0]
        self.assertEqual((row.alt_count, row.per_tail), (7, 1))
        self.assertAlmostEqual(row.momentum, self.realized[8]-self.realized[1])

    def test_last_trade_not_zero_turnover_or_future_valuation(self):
        day = self.day
        s = self.panels["ALT9USDT"]
        s[2*day-1, data.C] = 9999.
        s[2*day-1, data.Q] = 0.
        row = self.run_build().iloc[0]
        self.assertEqual((row.stale, row.missing_day), (1, 0))
        self.assertTrue(row.usable)
        self.assertAlmostEqual(row.alt_minus_btc, self.realized.mean()-.02)
        s[day:2*day, :] = np.nan
        row = self.run_build().iloc[0]
        self.assertEqual((row.alt_count, row.missing_day), (10, 1))
        self.assertFalse(row.usable)
        self.assertTrue(np.isnan(row.alt_minus_btc))

    def test_benchmark_gap_and_deterministic_rank_ties(self):
        self.panels["BTCUSDT"][2*self.day-1, data.Q] = 0.
        row = self.run_build().iloc[0]
        self.assertEqual(row.benchmark_missing, 1)
        self.assertFalse(row.usable)
        prior = np.ones((8, 5))
        np.testing.assert_array_equal(market.constituents(prior), np.arange(8))


class FourFactorRegression(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261215)
        self.days = pd.date_range("2025-01-01", periods=90)
        self.x = pd.DataFrame(rng.normal(0, .015, (90, 4)),
                              columns=market.FACTORS, index=self.days)
        noise = rng.normal(0, .002, 90)
        self.y = (.0001 + self.x.values @ np.array([.1, -.03, .08, .02])
                  + noise + np.roll(noise, 1)*.4)
        self.y[::4] = 0.

    def check_sandwich(self):
        # Direct dense covariance with exact calendar distances, independent of
        # the implementation's residual-influence and lag-summation approach.
        good = self.x.notna().all(axis=1).values
        when = np.flatnonzero(good)
        x = np.column_stack([np.ones(len(when)), self.x.values[good]])
        y = self.y[good]
        inv = np.linalg.inv(x.T @ x)
        b = inv @ x.T @ y
        scores = x * (y - x@b)[:, None]
        w = np.maximum(1 - abs(when[:, None]-when[None, :]) / 8, 0.)
        n, k = x.shape
        cov = (n/(n-k)) * inv @ scores.T @ w @ scores @ inv
        se = np.sqrt(cov[0, 0])
        result = market.regress(self.y, self.x)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["n"], n)
        self.assertEqual(result["missing_days"], 90-n)
        self.assertEqual(result["lag"], 7)
        self.assertAlmostEqual(result["alpha_bp"], 1e4*b[0])
        self.assertAlmostEqual(result["se_bp"], 1e4*se)
        self.assertAlmostEqual(result["lo_bp"], 1e4*(b[0]-se*norm.ppf(.975)))
        self.assertAlmostEqual(result["hi_bp"], 1e4*(b[0]+se*norm.ppf(.975)))
        self.assertAlmostEqual(result["p"], norm.sf(b[0]/se))
        self.assertAlmostEqual(result["r2"], 1-np.var(y-x@b)/np.var(y))
        np.testing.assert_allclose([result[f] for f in market.FACTORS], b[1:], atol=1e-12)

    def test_matches_dense_bartlett_hac_and_preserves_idle_days(self):
        self.check_sandwich()

    def test_calendar_distances_after_missing_quotes(self):
        self.x.iloc[[6, 13, 15, 16, 17, 52], 2] = np.nan
        self.check_sandwich()

    def test_idle_account_does_not_pass(self):
        r = market.regress(np.zeros(len(self.days)), self.x)
        self.assertEqual((r["alpha_bp"], r["lo_bp"], r["hi_bp"], r["p"], r["r2"]),
                         (0., 0., 0., 1., 0.))
        self.assertFalse(r["estimable"])
        json.dumps(r, allow_nan=False)

    def test_order_missing_pnl_and_singular_design_fail(self):
        with self.assertRaises(ValueError):
            market.regress(self.y, self.x.iloc[::-1])
        with self.assertRaises(ValueError):
            market.regress(pd.Series(self.y, index=self.days[::-1]), self.x)
        with self.assertRaises(ValueError):
            market.regress(self.y, self.x*0)
        self.y[12] = np.nan
        with self.assertRaises(ValueError):
            market.regress(self.y, self.x)


if __name__ == "__main__":
    unittest.main()
