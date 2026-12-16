"""Explanatory decomposition only. Kept outside all selection, training and eligibility steps."""
from rules7 import *
import ledger7
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor

def holding(tag,k,base):
    raw=pd.read_parquet(OUT/tag/(k+"_orders.parquet"))
    def original(name):
        return pd.read_csv(OUT/tag/(name+"_daily.csv")).net.to_numpy()
    def cash(name):
        return pd.read_parquet(OUT/tag/(name+"_trades.parquet"))
    def value(tr):
        return np.array([tr.pnl.sum(),tr.price.sum(),tr.funding.sum(),-tr.fees.sum(),-tr.penalty.sum()])/CASH
    v00=original(base)
    v11=original(k)
    baseline=value(cash(base))
    combined=value(cash(k))
    rows=[]
    for shock in (False,True):
        if shock:
            col="stress"
            v00=pd.read_csv(OUT/tag/(base+"_daily.csv"))[col].to_numpy()
            v11=pd.read_csv(OUT/tag/(k+"_daily.csv"))[col].to_numpy()
            baseline=value(pd.read_parquet(OUT/tag/(base+"_stress.parquet")))
            combined=value(pd.read_parquet(OUT/tag/(k+"_stress.parquet")))
        # Queue unchanged. Only the E-2 exit or only the E+1 postponement is suppressed.
        with patch.object(ledger7,"notices",lambda _:{}):
            enter,one,_=ledger7.replay(raw,k,tag,shock)
        plain=ledger7.entries
        with patch.object(ledger7,"entries",lambda _,q,s:plain(base,q,s)):
            leave,two,_=ledger7.replay(raw,k,tag,shock)
        v10=b.ledger.daily(one)
        v01=b.ledger.daily(two)
        entry=value(enter)
        exit=value(leave)
        terms={"defer":entry-baseline,"exit":exit-baseline,"joint":combined-baseline,
               "interaction":combined+baseline-entry-exit,
               "entry_half":(entry-baseline+combined-exit)/2,"exit_half":(exit-baseline+combined-entry)/2}
        daily=dict(defer=v10-v00,exit=v01-v00,joint=v11-v00,interaction=v11+v00-v10-v01,
                entry_half=(v10-v00+v11-v01)/2,exit_half=(v01-v00+v11-v10)/2)
        np.testing.assert_allclose(terms["entry_half"]+terms["exit_half"],terms["joint"],atol=1e-10)
        for ix,(name,f) in enumerate(terms.items()):
            np.testing.assert_allclose([f[0],f[1:].sum()],[daily[name].sum()]*2,atol=1e-10)
            lo,hi=b.inference.circular_ci(daily[name],seed=SEED+480)
            rows.append(dict(tag=tag,key=k,shock=shock,variant=name,delta=f[0],lo=lo,hi=hi,price=f[1],
                     funding=f[2],fees=f[3],penalty=f[4],deferred=int(enter.wait.gt(0).sum()),exited=int(leave.fee_exit.sum())))
        pd.DataFrame(daily).to_csv(DIAG/(tag+"_"+k+("_shock" if shock else "")+"_timing.csv"),index=False)
    return rows

def multiple(tag):
    x=scores(tag)
    src=source(tag)
    full=np.zeros(len(x),dtype=bool)
    for sym,idx in x.groupby("sym",sort=False).indices.items():
        a=bars(src,sym)
        low=a[:,ctx.L]
        n=np.r_[0,np.cumsum(np.isfinite(low)&(low>0),dtype=int)]
        j=x.t.to_numpy()[idx]-START[src]+1
        full[idx]=(n[j]-n[np.maximum(0,j-2*DAY)]==2*DAY)
    full_data=x[full]
    records=[]
    original=pd.read_csv(OUT/f"{tag}.csv").set_index("key")
    # No refitting or recalibration. Skip any signal with an incomplete 48-hour price history.
    for k in LABELS:
        q,_=ledger7.plan(full_data,k,tag)
        ref=pd.read_parquet(OUT/tag/(k+"_orders.parquet"))
        a=set(zip(q.sym,q.t))
        c=set(zip(ref.sym,ref.t))
        if len(a^c)==0:
            ret=original.loc[k,"ret"]
            count=original.loc[k,"n"]
        else:
            f,curve,missed=ledger7.replay(q,k,tag)
            ret=curve.pnl.sum()/CASH
            count=len(f)
        records.append(dict(tag=tag,key=k,excluded=int((~full).sum()),removed=len(c-a),added=len(a-c),
                      ret=original.loc[k,"ret"],strict=ret,delta=ret-original.loc[k,"ret"],trades=count))
    print(tag,"strict",len(records),flush=True)
    d=[]
    for k,base in PAIR[:3]:
        d.extend(holding(tag,k,base))
    print(tag,"timing",len(d),flush=True)
    return records,d

def positions():
    # Verify each anchor relative to the actual fill and exit.
    out=[]
    for tag in TAGS:
        for k in ("CrossS","WaitS","CrossL","WaitL"):
            z=pd.read_parquet(OUT/tag/(k+"_trades.parquet"))
            x=z.side.to_numpy()
            age=z["eta"].values
            assert (age==6).all()
            assert (z.enter==z.t+(7 if k.startswith("Wait") else 2)).all()
            out.append(dict(tag=tag,key=k,n=len(z),before=int(z.enter.lt(z.t+6).sum()),
                holding=int((z.enter.lt(z.t+6)&z.leave.ge(z.t+6)).sum()),late=int(z.enter.gt(z.t+6).sum())))
    pd.DataFrame(out).to_csv(DIAG/"anchor_positions.csv",index=False)

if __name__=="__main__":
    items,parts=[],[]
    with ProcessPoolExecutor(3) as pool:
        for a,b_ in pool.map(multiple,TAGS):
            items+=a;parts+=b_
    pd.DataFrame(items).to_csv(DIAG/"complete_history.csv",index=False)
    pd.DataFrame(parts).to_csv(DIAG/"timing.csv",index=False)
    positions()
