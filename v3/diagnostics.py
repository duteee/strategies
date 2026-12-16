"""After the frozen evaluation only. No outputs from this file enter model or policy selection."""
from common import *
from panels import NAMES,FOLDS,COLUMNS, train_frame,read,aligned
from learners import fit_mask,fit_rows,fit_arm,predict_arm
from engine import run
import run_experiment as ex

DIAG=OUT/"diagnostics"
DIAG.mkdir(exist_ok=True)


def matched():
    """Prespecified diagnostic for missing Bybit history. Use the X training and trading sample twice."""
    full=train_frame()
    z,skipped=fit_rows(full,"frozen")
    z=z.loc[fit_mask(z,"X")].copy()
    meta=json.loads((MODELS/"frozen/main.json").read_text())
    assert len(z)==meta["X"]["n"]
    cut=fit_arm(z,"I",DIAG)
    x=aligned("test")
    subset=x[x.x_coverage.eq(1)]
    pred,_=predict_arm(subset,"I",DIAG,"test")
    scores=pd.read_parquet(OUT/"test_scores.parquet")
    assert np.array_equal(scores.t,x.t) and np.array_equal(scores.sym,x.sym)
    obs=scores.loc[subset.index].copy()
    obs["I"]=pred
    obs["I_cut"]=cut
    rows=[]
    for k in ("I","X"):
        d,z,c=run(k,obs,"test",DIAG)
        rows.append(dict(d,train=meta["X"]["n"],observed=len(obs)))
    pd.DataFrame(rows).to_csv(DIAG/"matched.csv",index=False)
    print("Cross coverage matched",len(subset),flush=True)


def realized(x,tag):
    # One descriptive price response per UTC hour, never mix retrospective labels into input files.
    realized=np.full(len(x),np.nan)
    origin=history.start(tag)
    for s,ix in x.groupby("sym",observed=True).indices.items():
        a=history.bars(tag,s)
        i=x.t.to_numpy()[ix]+2-origin
        good=(i>=0)&(i+HOLD<len(a))
        j=i[good]
        gaps=np.cumsum((~np.isfinite(a[:,history.VW]))|(a[:,history.Q]<=0))
        ok=(gaps[j+HOLD]==gaps[j])&np.isfinite(a[j,history.VW])&(a[j,history.Q]>0)
        k=j[ok]
        realized[ix[good][ok]]=a[k+HOLD,history.VW].astype(float)/a[k,history.VW]-1.
    return realized


def information():
    rows=[]
    cols=["residual","rel12","of15","of60","oi_1h","top_pos_1h","crowd_gap","x_z288","x_lead12","imb1",
          "P","T","I","X","R","N","Q","D0","D1"]
    for tag in ["valid","test"]:
        x=aligned(tag)
        scores=pd.read_parquet(OUT/(tag+"_scores.parquet"))
        assert np.array_equal(x.sym,scores.sym) and np.array_equal(x.t,scores.t)
        # Use hourly decision moments, suppress individual missing values and stale order books.
        active=(x.t+1)%12==0
        f=x.loc[active,["t","sym","use_book"]+cols[:10]].copy()
        f.loc[f.use_book!=1,"imb1"]=np.nan
        for k in cols[10:]:
            f[k]=scores.loc[active,k]
        f["response"]=realized(f,tag)
        for name in cols:
            a=f[["t",name,"response"]].dropna()
            n=a.groupby("t").size()
            a=a[a.t.isin(n[n>=4].index)].copy()
            r=a.groupby("t")[[name,"response"]].rank()
            r-=r.groupby(a.t).transform("mean")
            xy=r[name]*r.response
            d=(xy.groupby(a.t).sum()/np.sqrt((r[name]**2).groupby(a.t).sum()*
                                             (r.response**2).groupby(a.t).sum())).dropna()
            m=d.groupby(history.date(d.index+1).to_period("M")).mean()
            rows.append(dict(tag=tag,feature=name,n=len(d),ic=d.mean(),median=d.median(),pos_months=(m>0).sum(),
                             months=len(m)))
        print("Cross-sectional diagnostics",tag,len(f),flush=True)
    pd.DataFrame(rows).to_csv(DIAG/"ic.csv",index=False)


def summary():
    sample=[]
    for tag in TAGS:
        f=read(tag)
        sample.append(dict(tag=tag,n=len(f),coins=f.sym.nunique(),t=f.t.nunique(),
                           flow=int(f.flow_ok.sum()),oi=int(f.oi_ok.sum()),oi4=int(f.oi_4h.count()),
                           bybit=int(f.x_coverage.sum()),book=int(f.use_book.sum())))
    pd.DataFrame(sample).to_csv(DIAG/"sample.csv",index=False)
    months=[]
    bycoin=[]
    byside=[]
    for key in NAMES:
        q=pd.read_parquet(OUT/"test"/f"{key}_trades.parquet")
        d=pd.read_csv(OUT/"test"/f"{key}_daily.csv")
        m=d.groupby(d.date.str[:7])[["net","btc_net","stress"]].sum()
        months.append(m.assign(key=key).reset_index())
        if q.empty:
            continue
        for field,ls in (("sym",bycoin),("side",byside)):
            b=q.groupby(field,observed=True).agg(n=("t","size"),net=("pnl","sum"),price=("price","sum"),
                    funding=("funding","sum"),cost=("fees","sum"),penalty=("penalty","sum"),
                    nominal=("nominal","sum"),worst=("pnl","min"))
            ls.append(b.assign(key=key).reset_index())
        if key=="Q":
            q=q.assign(minutes=5*(q.leave-q.enter))
            w=q.groupby("policy_h").agg(count=("side","size"),early=("early","sum"),minutes=("minutes","mean"),
                                        net=("pnl","sum"),opposite=("opposite","sum")).reset_index()
            w["policy_h"]=w.policy_h*5
            w.to_csv(DIAG/"stopping.csv",index=False)
    for name,seq in (("monthly",months),("assets",bycoin),("sides",byside)):
        pd.concat(seq,ignore_index=True).to_csv(DIAG/(name+".csv"),index=False)


if __name__=="__main__":
    assert (OUT/"case.csv").is_file()
    verify(ex.DESIGN)
    verify(ex.EVALUATION)
    matched()
    summary()
    information()
