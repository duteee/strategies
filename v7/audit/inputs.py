"""Read only scanner inputs. No price labels, scalers, scores or observed trading performance."""
from pathlib import Path
from collections import Counter
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from base7 import DATA,START,DAY,Q,H,L,RATE,bars,np,pd,CASE
from numpy.lib.stride_tricks import sliding_window_view

FLAGS=["stage_"+str(k) for k in range(6)]
CLOCK=["age","period","eta","last","previous","stable","rate_sum","rate_n"]
def equal(x,y):
    np.testing.assert_array_equal(x,y)

def check_section(src):
    cols=["sym","t","run","depth","amount","peak_age",*FLAGS,*CLOCK]
    x=pd.read_parquet(DATA/(src+"_events.parquet"),columns=cols)
    assert x.t.is_monotonic_increasing and not x.duplicated(["sym","t"]).any()
    assert x[FLAGS].isin((0,1)).all().all() and x[FLAGS].sum(axis=1).gt(0).all()
    cs=[]
    for s,g in x.groupby("sym",sort=False):
        a=bars(src,s)
        t=g.t.to_numpy()-START[src]
        assert t.min()>=DAY and t.max()<len(a)
        q=a[t[:,None]-np.arange(12),Q].astype(float)
        assert np.isfinite(q).all() and np.min(q)>0
        assert (q.sum(axis=1)>=1.e6).all() and np.min(q[:,0])>=5.e4
        third=np.partition(q,2,axis=1)[:,2]
        assert np.min(third)>=1.e4
        equal(third,g.depth)
        equal(q[:,0],g.amount)
        # A separate implementation using binary search into observed settlement times.
        r=a[:,RATE]
        ticks=np.flatnonzero(np.isfinite(r))
        n=ticks.searchsorted(t,"left")
        assert (n>=1).all()
        last=ticks[n-1]
        prev=ticks[np.maximum(0,n-2)]
        period=last-prev
        same=period==(prev-ticks[np.maximum(0,n-3)])
        stable=(n>=3)&np.isin(period,[12,24,48,96])&same&(t-last<period)
        equal(t-last,g.age)
        equal(r[last],g["last"])
        equal(np.where(n>=2,r[prev],np.nan),g.previous)
        equal(stable,g.stable)
        equal(np.where(stable,period,np.nan),g.period)
        equal(np.where(stable,period-t+last,np.nan),g.eta)
        sr=r[t[:,None]-np.arange(1,DAY+1)].astype(float)
        equal(np.isfinite(sr).sum(axis=1),g.rate_n)
        equal(np.nansum(sr,axis=1).astype("float32"),g.rate_sum)
        assert (g.age.between(1,108)).all()
        for col in FLAGS[:4]:
            assert np.all(np.diff(t[g[col].eq(1)])>=48)
        assert g.eta[g.stage_4.eq(1)].eq(6).all()
        assert g.age[g.stage_5.eq(1)].eq(1).all()
        assert g.loc[g.stage_0.eq(0),"run"].ge(.18).all()
        rec=dict(src=src,sym=s,case=int(s==CASE),n=len(g),
                 at_settlement=int(np.isfinite(r[t]).sum()),multi=int((g[FLAGS].sum(axis=1)>1).sum()),
                 expired_peak=int(g.peak_age.ge(DAY).sum()),
                 partial=0,partial_early=0,R_changed=0,delta_gt_01=0,drop18=0,drop50=0,
                 hot_lost=0,drift_lost=0,recover_lost=0,all_missing=0)
        # Sensitivity only: keep each high if all 288 of its prior lows were valid.
        # Preserve the original minimum history and candidate rows for all other checks.
        low=a[:,L]
        tally=np.r_[0,np.cumsum(np.isfinite(low)&(low>0),dtype=np.int64)]
        j=t+1
        full=tally[j]-tally[np.maximum(0,j-2*DAY)]==2*DAY
        if not full.all():
            sub=g[~full]
            u=t[~full]
            rec["partial"]=len(sub)
            rec["partial_early"]=int((u<2*DAY-1).sum())
            ids=u[:,None]-np.arange(DAY)
            ok=tally[ids]-tally[np.maximum(ids-DAY,0)]==DAY
            rr=np.full(ids.shape,-np.inf)
            windows=sliding_window_view(low,DAY)
            indices=np.unique(ids[ok])
            if len(indices):
                base=windows[indices-DAY].min(axis=1)
                ratio=a[indices,H].astype(float)/base.astype(float)-1
                rr[ok]=ratio[np.searchsorted(indices,ids[ok])]
            strict=np.max(rr,axis=1).astype("float32")
            old=sub.run.values
            assert np.all(strict<=old)
            rec["R_changed"]=int((strict!=old).sum())
            rec["delta_gt_01"]=int(((old-strict)>.01).sum())
            rec["all_missing"]=int((~np.isfinite(strict)).sum())
            rec["drop18"]=int(((old>=.18)&(strict<.18)).sum())
            rec["drop50"]=int(((old>=.50)&(strict<.50)).sum())
            for key,col,cut in (("hot_lost","stage_0",.5),("drift_lost","stage_4",.5),("recover_lost","stage_3",.35)):
                rec[key]=int((sub[col].eq(1)&sub["last"].ge(-.0005)&(old>=cut)&(strict<cut)).sum())
        cs.append(rec)
    return pd.DataFrame(cs)

if __name__=="__main__":
    tab=pd.concat([check_section(k) for k in ("history","recent")],ignore_index=True)
    summary=tab.drop(columns="sym").groupby(["src","case"]).sum()
    tab.to_csv(HERE/"input_by_symbol.csv",index=False)
    summary.to_csv(HERE/"input_summary.csv")
    print(summary.to_string())
    print(summary.sum())
