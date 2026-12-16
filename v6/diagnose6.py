"""Realized legs and capacity accounting. Derived after the trial. No selections or retraining."""
from shared6 import *
from train6 import scores
D=HERE/"diagnostics"
def trades(tag,key):
    return pd.read_parquet(STORE/tag/(key+"_trades.parquet"))

def attribute(tag):
    full=trades(tag,"PathBoth")
    solo=trades(tag,"PathLong")
    both=full[full.side>0]
    short=full[full.side<0]
    cols=SYMT+["pnl","qty","leave"]
    pool=solo[cols].merge(both[cols],on=SYMT,how="outer",indicator="which",suffixes=("_old","_new"),validate="one_to_one")
    same=pool.which=="both"
    for field in ["qty","pnl","leave"]:
        np.testing.assert_array_equal(pool.loc[same,field+"_old"],pool.loc[same,field+"_new"])
    removed=pool.which.eq("left_only")
    added=pool.which.eq("right_only")
    a=pool.loc[removed,"pnl_old"].sum()/CASH
    l=pool.loc[added,"pnl_new"].sum()/CASH
    s=short.pnl.sum()/CASH
    diff=(full.pnl.sum()-solo.pnl.sum())/CASH
    np.testing.assert_allclose(s+l-a,diff,atol=1.e-10)
    pool.to_parquet(D/f"{tag}_long_changes.parquet",index=False)
    return dict(tag=tag,common=int(same.sum()),lost=int(removed.sum()),new=int(added.sum()),shorts=len(short),
                standalone=solo.pnl.sum()/CASH,removed_net=a,added_net=l,change_long=l-a,short_net=s,
                both=full.pnl.sum()/CASH,delta=diff)

def adverse(z,tag):
    # Only fully interior candles count for the high. Close and execution stop on different clocks.
    x=z[z.side.lt(0)].copy().reset_index(drop=True)
    if x.empty:
        return x
    highs=np.full(len(x),np.nan)
    closed=np.full(len(x),np.nan)
    lag=2
    for sym,idx in x.groupby("sym",sort=False).indices.items():
        a=bars(tag,sym)
        offset=b.start(tag)
        for k in idx:
            q=x.iloc[k]
            i,j=int(q.enter)-offset,int(q.leave)-offset
            assert j>i and q.p0>0
            if j>i+1 and np.isfinite(a[i+1:j,H]).all():
                highs[k]=float(a[i+1:j,H].max())/q.p0-1
            m=np.flatnonzero(a[i:j,C].astype(float)/q.p0-1>=targets.GUARD)
            if len(m):
                closed[k]=m[0]+i+offset
                assert min(i+DAY,i+m[0]+lag)==j
            else:
                assert j-i==DAY
    x["interior_high"]=highs
    x["guard_tick"]=closed
    x["adverse_exit"]=x.p1/x.p0-1.
    x["per_usd"]=x.pnl/x.nominal
    return x

def cases():
    df=scores("case")
    merged=pd.concat([scores("test"),df],ignore_index=True)
    info=[]
    for k in LABELS:
        q,_=book.plan(merged,k,"test")
        z=q.loc[q.sym==CASE].reset_index(drop=True)
        t,c,_=book.replay(z,"case",k)
        t.to_parquet(D/f"{k}_case_slots.parquet",index=False)
        first=t.iloc[0] if len(t) else None
        row=dict(key=k,opportunities=int(df[k].ne(0).sum()),solo=len(trades("case",k)),filled=len(t),
                 first="" if first is None else first.signal_utc,side=0 if first is None else int(first.side),
                 net=c.pnl.sum(),longs=0,shorts=0,long_net=0.,short_net=0.)
        if len(t):
            l=t.side>0
            row.update(longs=int(l.sum()),shorts=int((~l).sum()),long_net=t.pnl[l].sum(),short_net=t.pnl[~l].sum())
        info.append(row)
    pd.DataFrame(info).to_csv(D/"fight.csv",index=False)

def analyse():
    from qlib.contrib.evaluate import risk_analysis
    D.mkdir(exist_ok=True)
    info=[]
    summary=[]
    risk=[]
    split=[]
    for tag in TAGS:
        summary.append(attribute(tag))
        tab=pd.read_csv(STORE/f"{tag}.csv")
        for r in tab.itertuples():
            key=r.key
            z=trades(tag,key)
            stress=pd.read_parquet(STORE/tag/(key+"_stress.parquet"))
            day=pd.read_csv(STORE/tag/(key+"_daily.csv"))
            ret=risk_analysis(day.net,N=365,freq=None,mode="sum").risk
            np.testing.assert_allclose([ret["mean"]*len(day),ret.information_ratio],[r.ret,r.sharpe_daily],atol=1.e-10)
            risk.append(dict(tag=tag,key=key,**ret.to_dict()))
            assert (z.side.isin([-1,1])).all() and not z.sym.eq(CASE).any()
            np.testing.assert_allclose(z.price,(z.p1-z.p0)*z.side*z.qty,atol=1.e-9)
            np.testing.assert_allclose(z.pnl,z.price+z.funding-z.fees-z.penalty,atol=1.e-9)
            np.testing.assert_allclose([z.pnl.sum()/CASH,stress.pnl.sum()/CASH],[r.ret,r.stress],atol=1.e-9)
            for side,group in z.groupby("side"):
                for stage,f in group.groupby("stage"):
                    split.append(dict(tag=tag,key=key,stage=stage,side=side,n=len(f),net=f.pnl.sum()/CASH,
                         win=f.pnl.gt(0).mean(),price=f.price.sum()/CASH,funding=f.funding.sum()/CASH))
                out=dict(tag=tag,key=key,side=side,n=len(group),net=group.pnl.sum()/CASH,
                         price=group.price.sum()/CASH,carry=group.funding.sum()/CASH,cost=group.fees.sum()/CASH,
                         penalty=group.penalty.sum()/CASH,no_credit=group.no_credit.sum()/CASH,win=group.pnl.gt(0).mean(),
                         held=(group.leave-group.enter).mean()*5,early=int(group.early.sum()),
                         usd=group.nominal.sum(),pnl_per_usd=group.pnl.sum()/group.nominal.sum(),
                         worst=(group.pnl/group.nominal).min(),worst_usd=group.pnl.min())
                if side<0:
                    a=adverse(z,tag)
                    a.to_parquet(D/(tag+"_"+key+"_shorts.parquet"),index=False)
                    m=a.guard_tick.notna()
                    out.update(triggered=int(m.sum()),past_guard=int((m&a.adverse_exit.gt(.15)).sum()),
                           gap20=int(a.adverse_exit.ge(.2).sum()),peak20=int(a.interior_high.ge(.20).sum()),
                           high_missing=int(a.interior_high.isna().sum()),worst_exit=a.adverse_exit.max(),
                           worst_sym=a.loc[a.per_usd.idxmin(),"sym"])
                info.append(out)
    pd.DataFrame(info).to_csv(D/"legs.csv",index=False)
    pd.DataFrame(summary).to_csv(D/"capacity.csv",index=False)
    pd.DataFrame(risk).to_csv(D/"qlib.csv",index=False)
    pd.DataFrame(split).to_csv(D/"stages.csv",index=False)
    cases()
    print("Verified",len(risk),"Qlib risks and",len(info),"legs.",flush=True)
if __name__=="__main__":
    analyse()
