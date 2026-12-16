"""Predeclared one-sided tests and post-selection diagnostics on the chronological holdout."""
import numpy as np
import pandas as pd
from ledger import CASH, weeks, daily
from data import DAY, WINDOWS

N=99999
SEED=20261215
PRIMARY=("p_coin","p_week_side","p_week_net","p_week_btc","p_symbol")


def holm(p):
    p=np.asarray(p,float)
    assert len(p) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    order=np.argsort(p)
    result=np.empty(len(p))
    result[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return result


def sign_p(v,seed,n=N):
    v=np.asarray(v,dtype=float)
    assert np.isfinite(v).all()
    v=v[v!=0]
    if not len(v):
        return 1.
    rng=np.random.default_rng(seed)
    hits=0
    batch=max(16,min(1024,2500000//len(v)))
    target=v.sum()-1e-12
    for i in range(0,n,batch):
        signs=rng.integers(0,2,(min(n-i,batch),len(v)),dtype=np.int8)*2-1
        sim=np.einsum("ij,j->i",signs,v,optimize=False)
        hits+=int(np.count_nonzero(sim>=target))
    return (1+hits)/(n+1)


def circular_ci(x,width=7,seed=SEED+20,n=20000):
    rng=np.random.default_rng(seed)
    values=np.empty(n)
    for i in range(0,n,500):
        starts=rng.integers(len(x),size=(min(n-i,500),(len(x)+width-1)//width,1))
        loc=(starts+np.arange(width))%len(x)
        values[i:i+len(loc)]=x[loc.reshape(len(loc),-1)[:,:len(x)]].sum(1)
    return np.quantile(values,[.025,.975])


def evaluate(z,curve):
    d=daily(curve)
    if not len(z):
        return dict(**{k:1. for k in PRIMARY},p14=1.,raw=1.,lo=0.,hi=0.)
    # Difference between realized and flipped PnL respects the full-loss floor in either direction.
    gross=(z.pnl-z.opposite)/(2*CASH)
    groups=(z.enter-WINDOWS["test"][0])//(7*DAY)
    coin_week=gross.groupby(groups).sum().to_numpy()
    syms=z.groupby("sym").pnl.sum().to_numpy()/CASH
    vec=[gross.to_numpy(),coin_week,weeks(d),weeks(daily(curve,"btc_net")),syms]
    p={name:sign_p(v,SEED+i) for i,(name,v) in enumerate(zip(PRIMARY,vec))}
    lo,hi=circular_ci(d)
    return dict(**p,p14=sign_p(weeks(d,14),SEED+5),raw=max(p.values()),lo=lo,hi=hi)


def near_overlap(a,b):
    if not min(len(a),len(b)):
        return 0.
    if len(a)>len(b):
        a,b=b,a
    match=0
    for key,g in a.groupby(["sym","side"],observed=True):
        ref=b[(b.sym==key[0])&(b.side==key[1])].enter.to_numpy()
        if len(ref):
            match+=sum(np.min(np.abs(ref-x))<=DAY for x in g.enter)
    return float(match/len(a))


def gate(r):
    tests={
        "验证期": bool(r.pass_valid), "至少100笔":r.n>=100, "至少30币":r.coins>=30, "至少60日":r.days>=60,
        "净收益":r.ret>0, "联合压力":r.stress>0,"扣正资金费":r.no_credit>0, "去最佳币":r.drop_coin>0,
        "去最佳周":r.drop_week>0,"四因子截距下界":r.lo_bp>0, "异常单全损":r.worst_bad>0,
        "1至8月":r.early_return>0,"Qlib":r.qlib_return>0,"分钟不利":r.minute>0,"Holm":r.holm<=.05
    }
    return [k for k,v in tests.items() if not v]
