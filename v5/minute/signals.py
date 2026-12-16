"""Closed one-minute bars mapped onto the V4 decision clock."""
from __future__ import annotations

import numpy as np

MS = 60_000
EPOCH_MS = int(np.datetime64('2024-07-01', 'ms').astype(np.int64))
WINDOW = 15
O, H, L, C, V, Q, N, TB, TQ = range(9)
N_FIELDS = 9
NAMES = tuple('m_' + s for s in (
    'imb1 imb3 imb5 imb15 imb_delta buy_share buy_streak trade_rate ticket '
    'ticket_delta hhi tail_share tail_ret absorb tail_gap tail_accel efficiency density_delta'
).split())
REF_NAMES = ('open', 'high', 'low', 'close', 'quote_volume', 'vwap', 'taker_quote', 'count')


def wanted(t):
    """Opening minute relative to 2024-07-01 UTC. Negative ticks are allowed."""
    return (np.asarray(t, dtype=np.int64)[:, None] + 1) * 5 + np.arange(-WINDOW, 0)


def validity(data):
    """Reasons may overlap. Missing or inactive bars never supply a feature."""
    o,h,l,c,v,q,n,b,a = data.T
    return {
        'nonfinite': ~np.isfinite(data).all(axis=1),
        'ohlc': (l <= 0) | (l > np.minimum(o,c)) | (h < np.maximum(o,c)),
        'inactive': (v <= 0) | (q <= 0) | (n <= 0) | (n != np.floor(n)),
        'taker': (b < 0) | (b > v) | (a < 0) | (a > q),
        'vwap': (q < v*l*.9999) | (q > v*h*1.0001),
    }


def locate(source, target):
    """Exact intersection. A missing minute can never shift a later bar into the window."""
    if len(source) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty
    pos = np.searchsorted(source, target)
    ok = pos < len(source)
    pos[~ok] = 0
    i,j = np.where(ok & (source[pos] == target))
    return i,j,pos[i,j]


def aggregate(a):
    """Recompute 5m bars from 5 contiguous active 1m bars."""
    if a.shape[1:] != (5, N_FIELDS): raise ValueError(a.shape)
    o,h,l,c,v,q,n,b,tq = a.transpose(2,0,1)
    return np.column_stack([o[:,0], h.max(1), l.min(1), c[:,-1], q.sum(1),
                            q.sum(1) / v.sum(1), tq.sum(1), n.sum(1)])


def disagreement(values, reference):
    """No unavailable reference is used in the exclusion rule. Counts are compared exactly."""
    rtol = (2e-6,2e-6,2e-6,2e-6,3e-5,3e-5,3e-5,0)
    atol = (0,0,0,0,.05,0,.05,0)
    finite = np.isfinite(reference)
    matches = np.abs(values - reference) <= np.abs(reference) * np.array(rtol) + np.array(atol)
    return finite & ~matches


def ratio(x, y):
    return np.divide(x, y, out=np.zeros_like(x, dtype='float64'), where=y > 0)


def factors(a):
    """One row per complete decision. All windows end immediately before t+1."""
    if a.shape[1:] != (WINDOW, N_FIELDS) or not np.isfinite(a).all():
        raise ValueError('Incomplete event supplied to factors')
    o,h,l,c,v,q,n,_,tq = a.transpose(2,0,1)
    signed = 2*tq - q
    def imb(s):
        return signed[:,s].sum(1) / q[:,s].sum(1)
    i1, i3, i5, i15 = (imb(slice(-k,None)) for k in (1,3,5,15))
    buy = signed > 0
    first = o[:,0]
    last = c[:,-1]
    total = q.sum(1)
    trades = n.sum(1)
    per_fill = total / trades
    old_fill = q[:,:10].sum(1) / n[:,:10].sum(1)
    new_fill = q[:,10:].sum(1) / n[:,10:].sum(1)
    path = np.abs(np.diff(np.log(np.column_stack((first,c))), axis=1)).sum(1)
    tail5 = np.log(last / c[:,9])
    prior10 = np.log(c[:,9] / first)
    amplitude = h.max(1) - l.min(1)
    vwap5 = q[:,10:].sum(1) / v[:,10:].sum(1)
    output = np.column_stack((
        i1, i3, i5, i15, i5 - imb(slice(None,10)),
        buy.mean(1), np.cumprod(buy[:,::-1],axis=1).sum(1),
        np.log1p(trades / 15), np.log1p(per_fill), np.log(new_fill / old_fill),
        ((q / total[:,None])**2).sum(1), q[:,-3:].sum(1) / total,
        np.log(last / c[:,11]), i15 - ratio(last-first, amplitude), last / vwap5 - 1,
        tail5 - prior10 / 2, ratio(np.log(last / first),path),
        np.log(4 * n[:,-3:].sum(1) / n[:,:12].sum(1))
    ))
    if output.shape != (len(a),len(NAMES)) or not np.isfinite(output).all():
        raise ArithmeticError('Invalid numeric output')
    return output.astype('float32')


def compute(t, a):
    valid = np.isfinite(a).all(2)
    count = valid.sum(1).astype('uint8')
    ready = count == WINDOW
    end = EPOCH_MS + (np.asarray(t, dtype='int64')+1)*MS*5
    asof = np.ma.MaskedArray(end,mask=~valid[:,-1])
    features = np.full((len(a), len(NAMES)), np.nan, dtype='float32')
    if ready.any(): features[ready] = factors(a[ready])
    return count, asof, features
