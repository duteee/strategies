"""Independent, bounded-memory re-derivation of the 5m premium estimate and schedule."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/"data"
START={"history":-367776,"recent":0}
LIMIT={"history":367776,"recent":258048}
SYMT=["sym","t"]
PRC=["premium","p15","p60","p240","p480","p_shift","index_move","proxy","ready",
     "pred","charge8","shock_rate","near","premium_sd"]

def prior_mean(v,i,counts,period,last):
    """Sum the past then add a constant projection times the remaining weight."""
    pred=np.full(len(i),np.nan)
    p=np.asarray(period,dtype=float)
    days=np.asarray(counts,dtype=int)
    # Group by number of available completed premium closes, not the forecast horizon.
    use=np.flatnonzero(np.isfinite(p)&(days>=3))
    assert (i[use]>=days[use]).all()
    if len(use):
        width=days[use]
        end=i[use]
        # Gather backward from i-1 only. Keep no earlier bars in the weighted average.
        widthmax=int(width.max())
        j=np.arange(1,widthmax+1)
        idx=np.maximum(end[:,None]-j,0)
        available=(j<=width[:,None])
        r=v[idx].astype(float)
        total=p[use]
        equal=total==12
        w=np.where(equal[:,None],1,width[:,None]-j+1)
        covered=np.where(equal,width,width*(width+1.)/2.)
        denominator=np.where(equal,total,total*(total+1.)/2.)
        completed=np.where(available,r*w,0.).sum(axis=1)
        forecast=r[:,:3].mean(axis=1)
        mean=(completed+(denominator-covered)*forecast)/denominator
        # Equivalent piecewise expression, independent of the clamp implementation.
        raw=np.where(mean<-.0004,mean+.0005,np.where(mean>.0006,mean-.0005,.0001))
        pred[use]=np.where(np.isfinite(mean), np.clip(raw*total/96.,-.025,.025),np.nan)
    estimate=np.where(np.isfinite(pred),pred,np.where(np.isfinite(p),last,np.nan))
    return pred,estimate

def validate(src):
    case="FIGHTUSDT"
    origin=START[src]
    def series(sym):
        f=ROOT/"premium"/"daily_repair"/src/(sym+".npy")
        a=np.load(f,allow_pickle=False,mmap_mode="r")
        assert a.shape==(LIMIT[src],) and a.dtype==np.float32
        return a
    def check(x,y,atol=1e-10,rtol=1e-6):
        np.testing.assert_allclose(x,y,atol=atol,rtol=rtol,equal_nan=True)
    x=pd.read_parquet(DATA/(src+"_events.parquet"),columns=SYMT+["stage_4","r12","age","period","eta","last"])
    p=pd.read_parquet(DATA/(src+"_premium.parquet"))
    pd.testing.assert_frame_equal(x[SYMT],p[SYMT],check_exact=True)
    assert list(p.columns)==SYMT+PRC
    summary={}
    for sym,rows in x.groupby("sym",sort=False).indices.items():
        v=series(sym)
        for j in range(0,len(rows),2048):
            loc=rows[j:j+2048]
            g=x.iloc[loc]
            a=p.iloc[loc]
            i=g.t.to_numpy()-origin
            assert i.min()>=96
            r=v[i[:,None]-np.arange(1,97)].astype(float)
            m15,m60,m240,m480=[np.mean(r[:,:k],axis=1) for k in (3,12,48,96)]
            pr,paid=prior_mean(v,i,g.age.to_numpy(),g.period.to_numpy(),g["last"].to_numpy())
            recomputed=np.column_stack([r[:,0],m15,m60,m240,m480,m15-m60,g.r12.to_numpy()-r[:,0]+r[:,12],
                    pr,np.isfinite(pr),paid,paid*96/g.period.to_numpy(),paid-g["last"].to_numpy(),
                    np.where(g.eta.to_numpy()<=6,paid,paid*0),np.std(r[:,:12],axis=1)])
            check(recomputed,a[PRC].to_numpy(),atol=5e-10)
        q=p.iloc[rows]
        summary[sym]=dict(source=src,sym=sym,case=int(sym==case),events=len(rows),proxy=int(q.proxy.notna().sum()),
                   fallback=int((q.proxy.isna()&q.pred.notna()).sum()),no_clock=int(q.pred.isna().sum()),
                   pre=int(x.stage_4.iloc[rows].sum()),notices=0,used=0)
    # Recompute each vendor-facing schedule element. Match all pre-funding event rows by timestamp.
    pre=x.stage_4.eq(1)
    premap={s:g[["t","proxy","pred"]].set_index("t") for s,g in p[pre].groupby("sym",sort=False)}
    assert all(q.index.is_unique for q in premap.values())
    prev={}
    for batch in pq.ParquetFile(DATA/(src+"_schedule.parquet")).iter_batches(batch_size=16384,use_threads=False):
        tab=batch.to_pandas()
        for sym,g in tab.groupby("sym",sort=False):
            v=series(sym)
            t=g.t.to_numpy()
            assert t.min()>prev.get(sym,origin-1) and np.all(np.diff(t)>0)
            prev[sym]=t[-1]
            assert g.due.eq(g.t+6).all()
            count=g.period.to_numpy()-6
            pr,pred=prior_mean(v,t-origin,count,g.period.to_numpy(),g["last"].to_numpy())
            check(pr,g.proxy,atol=5.e-15,rtol=1.e-10)
            check(pred,g.pred,atol=5.e-15,rtol=1.e-10)
            summary[sym]["notices"]+=len(g)
            if sym in premap:
                keep=premap[sym]
                rows=keep.index[(keep.index>=t[0])&(keep.index<=t[-1])]
                if len(rows):
                    ref=g.set_index("t").loc[rows]
                    target=keep.loc[rows]
                    check(ref.proxy,target.proxy)
                    check(ref.pred,target.pred)
                    for side in (-1,1):
                        np.testing.assert_array_equal((side*ref.pred>=.0005),(side*target.pred>=.0005))
                    summary[sym]["used"]+=len(rows)
    out=pd.DataFrame(summary.values())
    assert out.pre.eq(out.used).all()
    assert (out.proxy+out.fallback+out.no_clock).eq(out.events).all()
    return out

if __name__=="__main__":
    tabs=[]
    for k in ("history","recent"):
        t=validate(k)
        tabs.append(t)
        print(k,len(t),int(t.events.sum()),int(t.notices.sum()),flush=True)
    z=pd.concat(tabs,ignore_index=True)
    z.to_csv(HERE/"premium_by_symbol.csv",index=False)
    sums=z.drop(columns="sym").groupby(["source","case"]).sum()
    sums.to_csv(HERE/"premium_summary.csv")
    print(sums.to_string())
