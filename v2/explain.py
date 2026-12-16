"""Diagnostics only. This script cannot edit the shortlist, model, policy or acceptance table."""
import numpy as np
import pandas as pd
from data import DATA,OUT,ROOT,WINDOWS,CASE,DAY,MARK,VW,RATE,C,Q,date,start,bars
from model import MODEL
from evaluate import TRIALS,LOCK
from choose import verify

DRIVERS=["rel12","rel48","rel288","trend","residual","surge","vr","vwap_gap","rate",
         "vol288","draw","clv","run","span24","pred288"]


def frame(tag):
    pred=pd.read_parquet(OUT/"forecast.parquet" if tag=="test" else MODEL/"predictions.parquet")
    if tag=="test":
        x=pd.read_parquet(DATA/tag/"events.parquet",columns=["t","sym"]+DRIVERS[:-1])
        x=x[x.t.add(1).mod(6)==0]
        pred=x.merge(pred,on=["sym","t"],validate="1:1")
    assert not pred.sym.eq(CASE).any()
    pred=pred.reset_index(drop=True)
    target=np.full(len(pred),np.nan)
    offset=start(tag)
    # Ex-post 24-hour returns marked gross of fees, including the observed funding transfers.
    for s,loc in pred.groupby("sym",observed=True).indices.items():
        a=bars(tag,s)
        i=pred.t.values[loc]+2-offset
        j=i+DAY
        mask=j<len(a)
        i,j,rows=i[mask],j[mask],loc[mask]
        gaps=np.cumsum(~np.isfinite(a[:,C])|(a[:,Q]<=0)|(np.isfinite(a[:,RATE])&~(a[:,MARK]>0)))
        valid=(gaps[i]==gaps[j])&np.isfinite(a[i,VW])&np.isfinite(a[j,VW])
        carry=np.cumsum(np.nan_to_num(a[:,RATE].astype(float)*a[:,MARK]))
        gross=(a[j,VW].astype(float)-a[i,VW]-carry[j]+carry[i])/a[i,VW]
        target[rows[valid]]=gross[valid]
    pred["forward"]=target
    pred=pred.dropna(subset=["forward"])
    pred=pred[pred.groupby("t").t.transform("size")>=5]
    return pred


def rank_table(tag):
    z=frame(tag)
    cols=DRIVERS+["forward"]
    x=z.groupby("t")[cols].rank()
    x-=x.groupby(z.t).transform("mean")
    cov=x.mul(x.forward,axis=0).groupby(z.t).sum()
    ss=(x*x).groupby(z.t).sum()
    rho=cov/np.sqrt(ss.mul(ss.forward,axis=0)).replace(0,np.nan)
    daily=rho[DRIVERS].groupby(rho.index//DAY).mean()
    periods=date(daily.index.values*DAY)
    reports=[]
    for key in DRIVERS:
        d=daily[key].dropna()
        reports.append(dict(window=tag,feature=key,days=len(d),snapshots=int(rho[key].notna().sum()),
                            ic=d.mean(),positive=(d>0).mean(),sd=d.std()))
    daily.index=periods
    daily.to_csv(OUT/f"rank_ic_{tag}.csv",index_label="date")
    return reports


def supplements():
    docs=[]
    minutes=ROOT/"minutes/coverage.csv"
    if minutes.exists():
        m=pd.read_csv(minutes)
        assert not m.duplicated(["sym","tick"]).any()
        m=m.set_index(["sym","tick"])
    for k in pd.read_csv(OUT/"selected.csv").key:
        z=pd.read_parquet(TRIALS/"qlib"/(k+"_trades.parquet"))
        losses=z.late_loss.to_numpy(copy=True)
        lacking=np.flatnonzero(np.isnan(losses))
        if minutes.exists():
            for i in lacking:
                r=z.iloc[i]
                t=(r.sym,r.enter)
                u=(r.sym,r.leave)
                if t in m.index and u in m.index and bool(m.loc[t,"ok"]) and bool(m.loc[u,"ok"]):
                    left,right=m.loc[t],m.loc[u]
                    if not np.allclose([left.base,right.base],[r.p0,r.p1],rtol=3e-6,atol=0):
                        continue
                    losses[i]=r.qty*(max(0,r.side*(left.late-r.p0))+max(0,r.side*(r.p1-right.late)))
        net=np.where(np.isfinite(losses),z.pnl-losses,np.minimum(z.pnl,-z.nominal))
        docs.append(dict(key=k,earlier_missing=len(lacking),remaining=int(np.isnan(losses).sum()),
                         total=len(z),updated=net.sum()/100000))
    pd.DataFrame(docs).to_csv(OUT/"minute_supplement.csv",index=False)


def review():
    verify(LOCK)
    ic=rank_table("valid")+rank_table("test")
    pd.DataFrame(ic).to_csv(OUT/"information.csv",index=False)
    results=[]
    seq=[]
    for r in pd.read_csv(OUT/"selected.csv").itertuples():
        k=r.key
        z=pd.read_parquet(TRIALS/"test"/(k+"_trades.parquet"))
        d=pd.read_csv(TRIALS/"test"/(k+"_daily.csv"),parse_dates=["date"])
        monthly=d.groupby(d.date.dt.strftime("%Y-%m"))[["net","stress","btc_net"]].sum()
        monthly["key"]=k
        seq.append(monthly.reset_index())
        bysym=z.groupby("sym").agg(trades=("t","size"),pnl=("pnl","sum"),
                                   carry=("funding","sum"),fees=("fees","sum")).reset_index()
        bysym["key"]=k
        results.append(bysym)
    pd.concat(seq).to_csv(OUT/"month.csv",index=False)
    pd.concat(results).to_csv(OUT/"symbol.csv",index=False)
    supplements()


if __name__=="__main__":
    review()
