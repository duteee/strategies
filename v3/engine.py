"""Shared 5-minute order plan. The Q policy has strictly causal, side-specific stopping times."""
from common import *
from learners import COST, QSTEPS
from panels import NAMES
from ledger import CASH, describe, daily


def signals(scores,key):
    mag=scores[key].abs()
    use=mag.gt(0)&mag.ge(scores[key+"_cut"])&np.isfinite(mag)
    out=scores.loc[use,["sym","t","px","depth","amount","vol288"]].copy()
    out["side"]=np.sign(scores.loc[use,key]).astype(int)
    out["priority"]=mag[use]
    return out.sort_values(["t","priority","sym"],ascending=[True,False,True]).reset_index(drop=True)


def schedule(orders,scores):
    """For each decision k only the currently observable state and previous holds are needed.
    Reserve full time in the book. An earlier stop always takes priority over any later choice.
    """
    states=pd.MultiIndex.from_arrays([scores.sym,scores.t])
    assert states.is_unique
    side=orders.side.values
    out=[]
    for flip in (1,-1):
        life=np.full(len(orders),HOLD,dtype=np.int32)
        for k in range(1,QSTEPS):
            i=states.get_indexer(pd.MultiIndex.from_arrays([orders.sym,orders.t+12*k]))
            at_risk=(life==HOLD)
            life[(i<0)&at_risk]=k*12
            for a in (1,-1):
                rows=np.flatnonzero(at_risk&(i>=0)&(side*flip==a))
                q=scores[f"q_{a}_{QSTEPS-k}"].values[i[rows]]
                life[rows[~(q+2*COST>0)]]=k*12
        out.append(life)
    return out


def execute(orders,scores,key,tag,shock=False):
    if key!="Q" or not len(orders):
        return ledger.replay(tag,orders,HOLD,shock=shock,case=tag=="case")
    active=orders.copy()
    active["h"],active["reverse_h"]=schedule(active,scores)
    ledgers=[]
    zrows=[]
    missed=[]
    for h,sub in active.groupby("h"):
        z,c,m=ledger.replay(tag,sub,int(h),shock=shock,case=tag=="case")
        ledgers.append(c)
        if len(z):
            z["policy_h"]=h
            zrows.append(z)
        missed.extend(m)
    assert ledgers
    c=ledgers[0].copy()
    for col in ("pnl","btc_net","open_orders"):
        c[col]=sum(frame[col].values for frame in ledgers)
    c["equity"]=CASH+c.pnl.cumsum()
    c["drawdown"]=c.equity/np.maximum.accumulate(np.maximum(CASH,c.equity.to_numpy()))-1
    z=pd.concat(zrows,ignore_index=True).sort_values(["enter","sym"]).reset_index(drop=True) if zrows else pd.DataFrame()
    if not shock and len(z):
        # Direction test reruns the reverse policy, using its own stopping and risk exits.
        mirror=active.copy()
        mirror["side"]*=-1
        reverse=[]
        for h,sub in mirror.groupby("reverse_h"):
            other,_,_=ledger.replay(tag,sub,int(h),case=tag=="case")
            if len(other):
                reverse.append(other[["sym","enter","leave","pnl"]])
        opposite=pd.concat(reverse,ignore_index=True).rename(columns={"leave":"reverse_exit","pnl":"opposite"})
        z=z.drop(columns=["opposite"]).merge(opposite,how="left",on=["sym","enter"],validate="1:1")
        assert not z.opposite.isna().any()
    assert len(active)==len(z)+len(missed)
    assert c.open_orders.max()<=ledger.SLOTS
    if len(z):
        np.testing.assert_allclose(c.pnl.sum(),z.pnl.sum(),atol=1e-6)
    return z,c,missed


def run(key,scores,tag,base):
    left,right=WINS[tag]
    scores=scores.loc[(scores.t>=left)&(scores.t<right)]
    ev=signals(scores,key)
    orders,skip=ledger.plan(ev,(left,right),HOLD)
    z,c,m=execute(orders,scores,key,tag)
    summary=describe(z,c,m)
    summary.update(key=key,tag=tag,signals=len(ev),planned=len(orders),**skip)
    if tag not in ("qlib","case"):
        summary["worst_min"]=np.nan
        summary["lost_mark"]=np.nan
    if len(z):
        summary.update(longs=int((z.side>0).sum()),held_min=float((z.leave-z.enter).mean()*5),
                       max_loss_ticket=float(z.pnl.min()),penalties=float(z.penalty.sum()/CASH))
    stress=None
    out=base/tag
    out.mkdir(exist_ok=True,parents=True)
    if tag in ("test","valid","case"):
        stressed,cs,ms=execute(orders,scores,key,tag,True)
        summary.update(stress=daily(cs).sum(),stress_missed=len(ms),stress_dd=cs.drawdown.min(),
                       stress_over=int((stressed.share>1).sum()) if len(stressed) else 0)
        stress=daily(cs)
        stressed.to_parquet(out/f"{key}_stress.parquet",index=False)
        c["stress"]=cs.pnl
    if tag=="valid":
        d=daily(c)
        split=(history.tick("2025-10-01")-left)//DAY
        q3,q4=d[:split].sum(),d[split:].sum()
        summary.update(q3=q3,q4=q4,pass_valid=bool(min(summary["ret"],summary["stress"],q3,q4)>0
                       and summary["n"]>=40 and summary["coins"]>=15))
    if tag in ("valid","test"):
        pd.DataFrame(dict(date=history.date(np.arange(left,right,DAY)),net=daily(c),
                          btc_net=daily(c,"btc_net"),stress=stress)).to_csv(out/f"{key}_daily.csv",index=False)
        c.to_parquet(out/f"{key}_5m.parquet",index=False)
    z.to_parquet(out/f"{key}_trades.parquet",index=False)
    orders["missed"]=[(s,int(t)) in set(m) for s,t in zip(orders.sym,orders.t)]
    assert orders.missed.sum()==len(m)
    orders.to_parquet(out/f"{key}_orders.parquet",index=False)
    return summary,z,c
