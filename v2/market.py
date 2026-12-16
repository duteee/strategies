"""Daily UTC perpetual market controls for ex-post attribution only.

At UTC midnight fix the equal-weight alt basket from yesterday's completed
288 bars. Require positive turnover on both boundary bars and at least
2,000,000 USDT over yesterday. Rank yesterday's close/open returns, ties
alphabetically, and hold the best and worst fifths for the momentum factor.
Today's price return uses the prior close and last actual trade proxy today.
A missing session invalidates the factor, never the constituent or its weight.
No strategy, funding transfer, fitted return or future calendar membership
is used to select the daily basket. These are gross price indices.
"""
from math import erfc, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

import data


FACTORS = ("btc", "eth_minus_btc", "alt_minus_btc", "momentum")
MIN_DAY_QUOTE = 2_000_000.0
LAG = 7
Z95 = NormalDist().inv_cdf(0.975)


def daily_quotes(bars):
    """Summarize a whole number of UTC days. Zero-volume closes never set the mark."""
    if bars.ndim != 2 or len(bars) % data.DAY or bars.shape[1] <= data.Q:
        raise ValueError("Expected complete UTC days of five-minute OHLCQ rows")
    a = np.asarray(bars[:, :data.Q+1]).reshape(-1, data.DAY, data.Q+1)
    op, close, quote = (a[:, :, i] for i in (data.O, data.C, data.Q))
    complete = (np.isfinite(a).all(axis=(1, 2))
                & (a[:, :, :4] > 0).all(axis=(1, 2)) & (quote >= 0).all(axis=1))
    active = np.isfinite(close) & (close > 0) & np.isfinite(quote) & (quote > 0)
    eligible = (complete & active[:, 0] & active[:, -1]
                & (quote.sum(axis=1, dtype=float) >= MIN_DAY_QUOTE))
    age = np.argmax(active[:, ::-1], axis=1)
    last = np.where(active.any(axis=1), close[np.arange(len(a)), -1-age], np.nan)
    # The last column is the actual closing bar, absent if the bar had no trade.
    return np.column_stack([op[:, 0], close[:, -1], eligible, last,
                            np.where(active[:, -1], close[:, -1], np.nan)]).astype(float)


def constituents(previous):
    """Return indices from lagged fields only. Input assets must be alphabetically sorted."""
    ids = np.flatnonzero(previous[:, 2] == 1)
    yesterday = previous[ids, 1] / previous[ids, 0] - 1
    return ids[np.argsort(yesterday, kind="stable")]


def build(tag):
    """One row per requested UTC date, never exposing the pre-window warm-up."""
    left, right = data.WINDOWS[tag]
    origin = data.start(tag)
    if not (origin <= left < right) or any(x % data.DAY for x in (origin, left, right)):
        raise ValueError("Factor window must use UTC day boundaries")
    start = max(left-data.DAY, origin)
    dates = pd.date_range(data.date(left), periods=(right-left)//data.DAY,
                          freq="D", name="date")
    names = set(data.names(tag))
    if not set(data.INSTR) <= names:
        raise ValueError("Both BTC and ETH price histories are required")
    excluded = set(data.INSTR) | data.EXCLUDE | {data.CASE}
    alts = sorted(s for s in names-excluded if s.endswith("USDT"))
    if len(alts) < 5:
        raise ValueError("Too few perpetual contracts to construct both tails")

    def quotes(sym):
        a = data.bars(tag, sym)[start-origin:right-origin]
        if len(a) != right-start:
            raise ValueError(f"Incorrect UTC coverage for {sym}")
        return daily_quotes(a)

    btc, eth = (quotes(sym) for sym in ("BTCUSDT", "ETHUSDT"))
    alt = np.stack([quotes(s) for s in alts])
    rows = []
    for i in range((left-start)//data.DAY, len(btc)):
        if i == 0:  # The initial panel has no prehistory on its first day.
            rows.append(dict(alt_count=0, per_tail=0, missing_day=0, stale=0, benchmark_missing=2))
            continue
        ids = constituents(alt[:, i-1])
        n = len(ids)
        k = n // 5
        current = alt[ids, i]
        missing = ~np.isfinite(current[:, 3])
        stale = np.isfinite(current[:, 3]) & ~np.isfinite(current[:, 4])
        # The benchmarks require actual prints at both closing bars.
        b = btc[i, 4] / btc[i-1, 4] - 1
        e = eth[i, 4] / eth[i-1, 4] - 1
        benchmarks = int(not np.isfinite(b)) + int(not np.isfinite(e))
        equal = momentum = np.nan
        if k and not missing.any():
            r = current[:, 3] / alt[ids, i-1, 1] - 1
            equal = r.mean()
            momentum = r[-k:].mean() - r[:k].mean()
        rows.append(dict(btc=b, eth_minus_btc=e-b, alt_minus_btc=equal-b,
                         momentum=momentum, alt_count=n, per_tail=k,
                         missing_day=int(missing.sum()), stale=int(stale.sum()),
                         benchmark_missing=benchmarks))
    frame = pd.DataFrame(rows, index=dates)
    for name in FACTORS:
        if name not in frame:
            frame[name] = np.nan
    frame["usable"] = np.isfinite(frame[list(FACTORS)]).all(axis=1)
    return frame[[*FACTORS, "alt_count", "per_tail", "missing_day", "stale",
                  "benchmark_missing", "usable"]]


def regress(days, factors):
    """OLS with calendar-lag Bartlett HAC (n/(n-k)), one-sided alpha>0.

    Preserve all zero-PnL dates. If a control is unavailable, remove that date
    from the fit but retain a zero influence row in the UTC lag calculation.
    The 95% interval is two-sided. Returns are fractions, alpha is in bp/day.
    """
    y = np.asarray(days, dtype=float)
    if y.ndim != 1 or len(y) != len(factors) or not np.isfinite(y).all():
        raise ValueError("Expected one finite portfolio return per calendar day")
    idx = factors.index
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is not None and str(idx.tz) != "UTC":
            raise ValueError("Expected a UTC index")
        if (not idx.normalize().equals(idx)
                or not (idx[1:]-idx[:-1] == pd.Timedelta(days=1)).all()):
            raise ValueError("Factor dates must include every consecutive UTC day")
        if isinstance(days, pd.Series) and not days.index.equals(idx):
            raise ValueError("Strategy and market dates do not align")
    controls = factors.loc[:, list(FACTORS)].to_numpy(dtype=float)
    if np.isinf(controls).any():
        raise ValueError("Infinite market return")
    use = np.isfinite(controls).all(axis=1)
    if "usable" in factors and not np.array_equal(use, factors.usable.to_numpy()):
        raise ValueError("Factor missingness does not match the recorded coverage")
    x = np.column_stack([np.ones(int(use.sum())), controls[use]])
    n, k = x.shape
    if n <= k+LAG:
        raise ValueError("Not enough complete days for four-factor HAC inference")
    yy = y[use]
    beta, _, rank, _ = np.linalg.lstsq(x, yy, rcond=None)
    if rank != k:
        raise ValueError("Rank-deficient four-factor design")
    err = yy - x @ beta
    # Each date contributes its OLS residual times its intercept influence.
    g = np.zeros(len(y))
    g[use] = np.linalg.pinv(x)[0] * err
    variance = g @ g
    for j in range(1, LAG + 1):
        variance += 2 * (1-j/(LAG+1)) * (g[j:] @ g[:-j])
    se = sqrt(max(0., variance) * n/(n-k))
    centered = yy-yy.mean()
    sst = centered @ centered
    r2 = 1 - (err @ err)/sst if np.ptp(yy) > 0 and sst > 0 else 0.
    alpha = float(beta[0])
    if not np.any(yy):
        alpha = se = 0.
    # A perfect fit offers no residual information for a positive-alpha claim.
    estimable = se > np.finfo(float).eps * max(1., abs(alpha))
    p = .5*erfc(alpha / (se * sqrt(2))) if estimable else 1.
    lo = alpha - Z95*se
    hi = alpha + Z95*se
    if not estimable:
        lo, hi = min(0., lo), max(0., hi)
    return dict(n=int(n), days_total=len(y), missing_days=int((~use).sum()), lag=LAG,
                mean_bp=float(yy.mean()*1e4), alpha_bp=alpha*1e4,
                se_bp=se*1e4, lo_bp=lo*1e4, hi_bp=hi*1e4, p=p,
                r2=float(r2), estimable=bool(estimable),
                **{name: float(b) for name, b in zip(FACTORS, beta[1:])})
