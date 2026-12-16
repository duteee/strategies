"""Causal reservation ledger and additive 5m mark-to-market for linear perpetual futures."""
from collections import Counter
import math
import numpy as np
import pandas as pd
from data import DAY, WINDOWS, VW, C, Q, RATE, MARK, LATE, date, bars, start, panel, CASE

CASH=100000.
SLOTS=10
BAND=.18
BASE_COST=.001


def plan(events, window, h):
    lo,hi=window
    assert events.t.is_monotonic_increasing and not events.duplicated(["sym","t"]).any()
    # Both scenarios use the same fixed end embargo and full reservation, even for non-fills.
    cut=(events.t>=lo)&(events.t+h+3<hi)
    x=events[cut]
    usd=np.minimum.reduce([np.full(len(x),500.),45/np.maximum(x.vol288.values,.06),
                           .005*x.amount.values,.005*x.depth.values])
    qty=np.floor(usd.astype(float)/x.px.values*1e6)/1e6
    till={}
    scheduled=[]
    skips=Counter(boundary=int((~cut).sum()))
    for n,(s,t) in enumerate(zip(x.sym.values,x.t.values)):
        if t<till.get(s,-1):
            skips["reserved"]+=1
            continue
        if len(till)>=SLOTS:
            till={k:v for k,v in till.items() if v>t}
            if len(till)>=SLOTS:
                skips["slots"]+=1
                continue
        if usd[n]<25 or qty[n]<=0:
            skips["minimum"]+=1
            continue
        till[s]=int(t+h+3)
        scheduled.append(n)
    sel=x.iloc[scheduled].copy().reset_index(drop=True)
    sel["qty"]=qty[scheduled]
    assert sum(skips.values())+len(sel)==len(events)
    return sel,dict(skips)


def cost(share,shock):
    # Price impact sensitivity in addition to baseline costs. No fee rebate for low participation.
    return BASE_COST*(2 if shock else 1)+min(.10,max(0,share-.01)*.10)


def trade(a,b,i,h,qty,side,shock):
    delay=3 if shock else 2
    if not np.isfinite(a[i,VW]) or not a[i,Q]>0:
        return None
    p=float(a[i,VW])
    stop=np.flatnonzero(np.abs(a[i:i+h,C]/p-1)>=BAND)
    j=min(i+h,i+int(stop[0])+delay) if len(stop) else i+h
    z=a[i:j+1]
    q0=p*qty
    # Inability to price an exit cannot retroactively cancel an entry.
    bad_close=not (np.isfinite(a[j,VW]) and a[j,Q]>0)
    broken=not np.isfinite(z[:,C]).all() or bool((z[:,Q]<=0).any())
    exit_px=p if bad_close else float(a[j,VW])
    cash=qty*side*(exit_px-p)
    s0=q0/float(a[i,Q])
    s1=qty*exit_px/float(a[j,Q]) if not bad_close else 1.
    fee0=q0*cost(s0,shock)
    fee1=qty*exit_px*cost(s1,shock)
    # Fills are spread over a bar. Exclude settlement at entry open, include it at exit open.
    when=np.flatnonzero(np.isfinite(z[1:,RATE]))+1
    marks=z[when,MARK].astype(float)
    prev=np.flatnonzero(np.isfinite(a[max(0,i-108):i+1,RATE]))
    ago=min(i,108)-prev[-1] if len(prev) else 109
    bad_funding=(not (np.isfinite(marks)&(marks>0)).all() or np.max(np.diff(np.r_[-ago,when,j-i]))>108)
    carry=-side*qty*np.nan_to_num(marks)*z[when,RATE].astype(float)
    funding=carry.sum()
    anomaly=bad_close or broken or bad_funding or max(s0,s1)>1.
    pnl=cash+funding-fee0-fee1
    penalty=max(0.,pnl+q0) if anomaly else 0.
    pnl-=penalty
    opposite=-cash-funding-fee0-fee1
    if anomaly:
        opposite=min(opposite,-q0)
    close=z[:,C].astype(float)
    close[-1]=exit_px
    if not np.isfinite(close).all():
        close=pd.Series(np.r_[p,close]).ffill().to_numpy()[1:]
    delta=np.diff(np.r_[p,close])*side*qty
    delta[0]-=fee0
    delta[-1]-=fee1+penalty
    delta[when]+=carry
    beta=b[i:j+1,C].astype(float)
    bp=float(b[i,VW]) if b[i,VW]>0 else float(b[i,C])
    beta[-1]=b[j,VW] if b[j,VW]>0 else b[j,C]
    bench_stale=not (b[i,Q]>0 and b[j,Q]>0)
    if not (np.isfinite(beta).all() and bp>0):
        raise ValueError("BTC benchmark close missing")
    residual=delta-np.diff(np.r_[bp,beta])*(side*q0/bp)
    # Reprice both sides at the worse of the chosen VWAP and a 1-min shifted 5-min VWAP.
    valid_late=np.isfinite(a[i,LATE]) and np.isfinite(a[j,LATE])
    if valid_late:
        slippage=qty*(max(0.,side*(float(a[i,LATE])-p))+max(0.,side*(exit_px-float(a[j,LATE]))))
    else:
        slippage=np.nan
    record=dict(p0=p,p1=exit_px,nominal=q0,share=max(s0,s1),price=cash,funding=funding,
                no_credit=pnl-np.maximum(carry,0).sum(),fees=fee0+fee1,penalty=penalty,pnl=pnl,opposite=opposite,
                early=(j<i+h),anomaly=anomaly,bad_exit=bad_close,gap=broken,bad_rate=bad_funding,
                btc_net=residual.sum(),bench_stale=bench_stale,late_loss=slippage)
    return record,delta,residual


def replay(tag,orders,h,shock=False,case=False):
    win=WINDOWS[tag]
    src=panel(tag)
    offset=start(src)
    lo,hi=win
    b=bars(src,"BTCUSDT")
    change,excess,activity=np.zeros((3,hi-lo))
    rows=[]
    misses=[]
    for s,g in orders.groupby("sym",observed=True,sort=False):
        assert (s==CASE)==case
        a=bars(src,s)
        for r in g.itertuples(index=False):
            i=int(r.t)+2+int(shock)
            out=trade(a,b,i-offset,h,r.qty,r.side,shock)
            if out is None:
                misses.append((s,int(r.t)))
                continue
            record,delta,rel=out
            j=i+len(delta)-1
            assert lo<=i<j<hi and j<=i+h
            loc=slice(i-lo,j-lo+1)
            change[loc]+=delta
            excess[loc]+=rel
            activity[loc]+=1
            rows.append(dict(sym=s,t=r.t,side=r.side,enter=i,leave=j,qty=r.qty,decision=r.px,**record))
    assert activity.max()<=SLOTS and len(rows)+len(misses)==len(orders)
    z=pd.DataFrame(rows)
    if len(z):
        z=z.sort_values(["enter","sym"]).reset_index(drop=True)
        assert (z.enter==z.t+2+int(shock)).all()
        assert (z.groupby("sym").leave.shift().fillna(-1)<z.enter).all()
        z["signal_utc"]=date(z.t+1)
        z["entry_start_utc"]=date(z.enter)
        z["exit_start_utc"]=date(z.leave)
        assert np.isfinite(change).all() and np.isfinite(excess).all()
        np.testing.assert_allclose([change.sum(),excess.sum()],[z.pnl.sum(),z.btc_net.sum()],atol=1e-6)
    nav=CASH+change.cumsum()
    dd=nav/np.maximum.accumulate(np.maximum(CASH,nav))-1
    ledger=pd.DataFrame(dict(utc=date(np.arange(lo+1,hi+1)),pnl=change,btc_net=excess,
                             equity=nav,drawdown=dd,open_orders=activity.astype(int)))
    return z,ledger,misses


def daily(curve,k="pnl"):
    return curve[k].values.reshape(-1,DAY).sum(1)/CASH


def weeks(x,n=7):
    return np.add.reduceat(np.asarray(x,float),np.arange(0,len(x),n))


def describe(z,curve,misses):
    d=daily(curve)
    w=weeks(d)
    results=dict(n=len(z),missed=len(misses),ret=d.sum(),dd=curve.drawdown.min(),
                 score=w.mean()/w.std(ddof=1) if w.std()>0 else -1e9)
    if not len(z):
        return dict(**results,coins=0,days=0,no_credit=0.,drop_week=0.,drop_coin=0.,worst_bad=0.,
                    btc_net=0.,anomaly=0,over_volume=0,worst_min=np.nan,lost_mark=0,fees=0.,price=0.,funding=0.)
    bysym=z.groupby("sym").pnl.sum()/CASH
    return dict(**results,coins=len(bysym),days=int((z.enter//DAY).nunique()),win=float((z.pnl>0).mean()),
                median=z.pnl.median(),price=z.price.sum()/CASH,fees=z.fees.sum()/CASH,funding=z.funding.sum()/CASH,
                no_credit=z.no_credit.sum()/CASH,btc_net=z.btc_net.sum()/CASH,anomaly=int(z.anomaly.sum()),
                worst_bad=(np.where(z.anomaly,np.minimum(-z.nominal,z.pnl),z.pnl).sum()/CASH),
                best=bysym.idxmax(),drop_coin=d.sum()-bysym.max(),drop_week=d.sum()-w.max(),
                cap_over=int((z.share>.01).sum()),cap_max=z.share.max(),over_volume=int((z.share>1).sum()),
                lost_mark=int(z.late_loss.isna().sum()),worst_min=(np.where(z.late_loss.isna(),np.minimum(-z.nominal,z.pnl),z.pnl-z.late_loss).sum()/CASH
                      if z.late_loss.notna().any() else np.nan),
                mean_usd=z.nominal.mean(),turnover=(z.nominal+z.p1*z.qty).sum()/CASH,
                sharpe_daily=d.mean()/d.std(ddof=1)*np.sqrt(365) if d.std()>0 else 0,peak=int(curve.open_orders.max()))
