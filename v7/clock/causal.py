"""Estimate a 5-minute funding clock only from settlement observations.

At the close of bar i, at most the settlement stamped at the open of i-1 is
available. A forecast is usable only while its expected open is strictly
later than i. No realized future value, symbol, date or schedule is required.
"""
import numpy as np

PERIODS = (12, 24, 48, 96)


def compute(rate):
    """Return latest two visible rates plus an expiring cadence estimate.

    Every output is a new array of the same length as the numeric vector
    rate. NaN denotes an unavailable value. Stable is boolean. Age is the
    number of bars between the last visible settlement open and open i.
    Eta is measured from open i, so eta == 1 means the next open.
    """
    r = np.asarray(rate)
    if r.ndim != 1 or r.dtype.kind not in "iuf":
        raise ValueError("rate must be a one-dimensional real numeric vector")
    n = r.size
    valid = np.isfinite(r)
    ticks = np.flatnonzero(valid)
    values = np.full(len(ticks)+1, np.nan)
    values[1:] = r[ticks]

    # Prefix count at i excludes i. Appending a new observation can only
    # affect prefix counts strictly after its own index.
    seen = np.zeros(n, dtype=np.intp)
    if n > 1:
        np.cumsum(valid[:-1], dtype=np.intp, out=seen[1:])
    stamp = np.full(len(ticks)+1, np.nan)
    stamp[1:] = ticks
    cadence = np.full(len(ticks)+1, np.nan)
    if len(ticks) >= 3:
        gaps = np.diff(ticks)
        recent = gaps[1:]
        good = (gaps[:-1] == recent) & np.isin(recent, PERIODS)
        cadence[3:] = np.where(good, recent, np.nan)

    age = np.arange(n, dtype=np.float64) - stamp[seen]
    period = cadence[seen]
    stable = age < period
    # Expired estimates have no authority to roll forward indefinitely.
    period[~stable] = np.nan
    return dict(last=values[seen], previous=values[np.maximum(seen-1, 0)],
                age=age, period=period, eta=period-age, stable=stable)
