"""Frozen-score diagnosis. No functions here train an estimator, set an entry or release an account."""
from context import *
from fit_tree import LABELS,forecast,FOLDS
from tail_check import statistic,concordance
from sklearn.metrics import roc_auc_score,average_precision_score
import experiment as exp
D=OUT/"diagnostics"
D.mkdir(exist_ok=True)
V4D=V4/"output"/"diagnostics"
STAGE=["first","repeat","reclaim","probe","press"]


def labelled(tag,p):
    f=pd.read_parquet(HOME/(source(tag)+"_full.parquet"))
    l,r=WINS[tag]
    right=p.loc[p.t+DAY+3<r].reset_index(drop=True)
    assert right.t.ge(l).all()
    f=right.merge(f,how="left",on=["sym","t"],validate="one_to_one",indicator=True)
    assert f._merge.eq("both").all() and f.sym.eq(CASE).eq(tag=="case").all()
    f=f.drop(columns="_merge")
    return f


def auc(y,p):
    return roc_auc_score(y,p) if 0<y.sum()<len(y) else np.nan


def ap(y,p):
    return average_precision_score(y,p) if y.sum()>0 else np.nan


def conditional(y,score,week,n,rng):
    obs=auc(y,score)
    if not np.isfinite(obs):
        return np.nan,np.nan,np.nan
    counts=concordance(score,y,week,n)
    np.testing.assert_allclose(statistic(counts,np.ones((1,n)))[0],obs,atol=1e-11)
    # Resample complete 7-day groups together across assets, retaining the shorter terminal group.
    parts=[statistic(counts,rng.multinomial(n,np.full(n,1./n),size=1000).astype(float)) for _ in range(20)]
    ans=np.concatenate(parts)
    lo,hi=np.nanquantile(ans,[.025,.975])
    return lo,hi,int(np.isfinite(ans).sum())


def discrimination(tag,model,f,v,d,direct=None,large=None,ci=False):
    y=f.ret.values
    assert np.isfinite(y).all() and np.isfinite(d).all()
    up=y>=.2
    down=y<=-.2
    tail=up|down
    p=direct if direct is not None else v*d
    rec=dict(tag=tag,model=model,events=len(y),up=int(up.sum()),down=int(down.sum()),
        extreme=int(tail.sum()),big=int((y>=.5).sum()),up_rate=up.mean(),up20_auc=auc(up,p),
        up20_brier=np.mean((up-p)**2),up20_ap=ap(up,p),direction_auc=auc(up[tail],d[tail]),
        big_auc=auc(y>=.5,large) if large is not None else np.nan,
        big_ap=ap(y>=.5,large) if large is not None else np.nan)
    if v is not None:
        rec.update(vol_auc=auc(tail,v),vol_ap=ap(tail,v),vol_rate=tail.mean(),
           vol_brier=np.mean((tail-v)**2),direction_brier=np.mean((up[tail]-d[tail])**2) if tail.any() else np.nan,
           predicted_up=p.mean(),predicted_vol=v.mean())
    if ci:
        left,right=WINS[tag]
        week=(f.t.values[tail]-left)//(7*DAY)
        lo,hi,draws=conditional(up[tail],d[tail],week,int(np.ceil((right-left)/(7*DAY))),np.random.default_rng(SEED+50))
        rec.update(direction_lo=lo,direction_hi=hi,draws=draws)
    return rec


def assess(tag):
    x=forecast(tag)
    f=labelled(tag,x)
    f.to_parquet(D/(tag+"_labelled.parquet"),index=False)
    table=[]
    for name,part in [("all",f),("early",f[f.stage>=3]),("established",f[f.stage<3])]+[(nm,f[f.stage==i]) for i,nm in enumerate(STAGE)]:
        z=part[part.ret.notna()]
        if not len(z):
            continue
        r=discrimination(tag,"Split",z,z.v.values,z.d.values,large=(z.v*z.d*z.u).values,ci=name=="all")
        r.update(stage=name,known=len(z),registered=len(part),assets=z.sym.nunique(),
               touch=z.top.ge(.2).mean(),adverse=z.bottom.le(-.15).mean(),stopped=z.stopped.mean(),
               ret4=z.ret4.mean(),ret24=z.ret.mean(),up50=z.ret.ge(.5).mean(),signed=z.ret.median())
        table.append(r)
    z=f[f.ret.notna()]
    specs=[("Direct",None,z.q.values,z.q.values),("Split",z.v.values,z.d.values,None),
           ("Temporal",z.nv.values,z.nd.values,None),("Mix",(z.v.values+z.nv.values)/2,(z.d.values+z.nd.values)/2,None)]
    cmp=[discrimination(tag,name,z,v,d,direct=u,ci=tag!="case") for name,v,d,u in specs]
    for a in cmp:
        if a["model"]=="Direct":
            a["vol_auc"]=auc(z.ret.abs().ge(.2).values,z.q.values)
    chosen=[]
    for key in LABELS:
        event=f.loc[f[key]>0]
        y=event.loc[event.ret.notna()]
        report=dict(tag=tag,key=key,all=int((x[key]>0).sum()),in_window=len(event),known=len(y))
        if len(y):
            report.update(touch=y.top.ge(.20).mean(),up=y.ret.ge(.20).mean(),huge=y.ret.ge(.50).mean(),
                       down=y.ret.le(-.20).mean(),stopped=y.stopped.mean(),mean=y.ret.mean(),median=y.ret.median(),
                       early=y.stage.ge(3).mean(),coins=y.sym.nunique(),extremes=int(y.ret.abs().ge(.20).sum()))
        chosen.append(report)
    return table,cmp,chosen


def first(t,lo,hi):
    n=t.searchsorted(lo)
    return int(t[n]) if n<len(t) and t[n]<=hi else np.nan


def clockbook(f):
    return {s:g.t.values for s,g in f.sort_values("t").groupby("sym",observed=True,sort=False)}


def episodes():
    frame=pd.read_csv(V4D/"episodes.csv")
    ep=frame.loc[frame.sym!=CASE].reset_index(drop=True)
    assert len(ep)==983
    x=forecast("test")
    at=clockbook(x)
    new=clockbook(x[x.stage>=3])
    regular=clockbook(x[x.stage<=2])
    a=np.array([],int)
    records=[]
    for z in ep.itertuples():
        start=first(at.get(z.sym,a),z.t,z.end)
        extra=first(new.get(z.sym,a),z.t,z.end)
        prior=first(regular.get(z.sym,a),z.t,z.end)
        records.append(dict(sym=z.sym,t=z.t,end=z.end,liquid=z.liquid,v4=z.new,v4_long=prior,
                          early=extra,v5=start,ahead=5*(z.new-start),lead=5*(z.end-start)))
    g=pd.DataFrame(records)
    g.to_csv(D/"episodes.csv",index=False)
    hit=[]
    for label,y in (("all",g),("liquid",g[g.liquid])):
        m=y.ahead.notna()
        bothlong=y.v4_long.notna()&y.v5.notna()
        shift=5*(y.v4_long-y.v5)
        assert shift[bothlong].min()>=0
        hit.append(dict(earlier_long=int((shift>0).sum()),median_earlier_long=shift[shift>0].median(),pool=label,n=len(y),coins=y.sym.nunique(),v4=y.v4.count(),v4_long=y.v4_long.count(),
             new_phase=y.early.count(),v5=y.v5.count(),both=m.sum(),earlier=y.ahead.gt(0).sum(),later=y.ahead.lt(0).sum(),
             same=y.ahead.eq(0).sum(),gained=(y.v4.isna()&y.v5.notna()).sum(),lost=(y.v4.notna()&y.v5.isna()).sum(),
             median=y.ahead.median(),shifted=y.loc[m&y.ahead.ne(0),"ahead"].median(),
             advance30=y.lead.ge(30).sum(),lead=y.lead.median()))
    pd.DataFrame(hit).to_csv(D/"coverage.csv",index=False)
    details=[]
    docs=[]
    for k in LABELS:
        sel=clockbook(x[x[k]>0])
        log=pd.read_parquet(OUT/"test"/(k+"_trades.parquet"))
        if len(log):
            assert log.enter.eq(log.t+2).all()
        live=clockbook(log) if len(log) else {}
        rows=[]
        for z in ep.itertuples():
            signal=first(sel.get(z.sym,a),z.t,z.end)
            entry=first(live.get(z.sym,a),z.t,z.end)
            if np.isfinite(entry):
                assert signal<=entry
            lead=5*(z.end-entry-2)
            rows.append(dict(key=k,sym=z.sym,t=z.t,liquid=z.liquid,pick=signal,order=entry,minutes=lead))
        f=pd.DataFrame(rows)
        details.append(f)
        for label,part in [("all",f),("liquid",f[f.liquid])]:
            docs.append(dict(key=k,pool=label,n=len(part),signals=part.pick.count(),filled=part.order.count(),
                         timely=part.minutes.gt(0).sum(),early30=part.minutes.ge(30).sum(),
                         median=part.loc[part.minutes>0,"minutes"].median()))
    pd.DataFrame(docs).to_csv(D/"entry_coverage.csv",index=False)
    pd.concat(details,ignore_index=True).to_csv(D/"entry_times.csv",index=False)

def monthly():
    rows=[]
    by_asset=[]
    for tag in ("valid","external","test"):
        for key in LABELS:
            path=OUT/tag
            z=pd.read_csv(path/f"{key}_daily.csv")
            y=z.groupby(z.date.str[:7])[["net","stress","btc_net"]].sum().reset_index()
            rows.append(y.assign(tag=tag,key=key))
            orders=pd.read_parquet(path/f"{key}_trades.parquet")
            if len(orders):
                a=orders.groupby("sym").agg(n=("pnl","size"),net=("pnl","sum"),price=("price","sum"),
                             carry=("funding","sum"),cost=("fees","sum"),penalty=("penalty","sum")).reset_index()
                by_asset.append(a.assign(tag=tag,key=key))
    pd.concat(rows,ignore_index=True).to_csv(D/"months.csv",index=False)
    pd.concat(by_asset,ignore_index=True).to_csv(D/"assets.csv",index=False)


def scorebands(tag):
    f=pd.read_parquet(D/f"{tag}_labelled.parquet")
    rows=[]
    z=f[f.ret.notna()].copy()
    z["vol_bin"]=pd.cut(z.vol288,[-np.inf,.15,.3,.6,np.inf],labels=False)
    z["week"]=(z.t-WINS[tag][0])//(7*DAY)
    z["up"]=z.ret.ge(.20).astype(float)
    z["dn"]=z.ret.le(-.20).astype(float)
    z["big"]=z.ret.ge(.50).astype(float)
    z["tilt"]=z.up-z.dn
    z["path"]=z.netlong.ge(.20).astype(float)
    topics=["up","dn","big","tilt","path","netlong"]
    from fit_tree import REGIMES
    for k in LABELS:
        pool=z[z.stage.isin(REGIMES.get(k,range(5)))].copy()
        pool["chosen"]=pool[k].gt(0).astype(float)
        chosen=pool.chosen==1
        if not chosen.any():
            continue
        m=pool.groupby(["week","stage","vol_bin"])[topics+["chosen"]].transform("mean")
        y=(pool[topics]-m[topics]).mul(pool.chosen-m.chosen,axis=0)
        for i,c in enumerate(topics):
            avg=m.loc[chosen,c].mean()
            value=pool.loc[chosen,c].mean()
            delta=value-avg
            assert abs(y[c].sum()/chosen.sum()-delta)<1e-8
            rec=dict(tag=tag,key=k,target=c,n=int(chosen.sum()),base=pool[c].mean(),reference=avg,
                     selected=value,delta=delta)
            rows.append(rec)
    return rows


def run():
    assert (OUT/"final.csv").exists()
    check(HOME/"predictions.sha256")
    all_stages=[]
    estimates=[]
    selected=[]
    for tag in ("valid","external","test","qlib","case"):
        a,bx,c=assess(tag)
        all_stages+=a
        estimates+=bx
        selected+=c
    pd.DataFrame(all_stages).to_csv(D/"stages.csv",index=False)
    pd.DataFrame(estimates).to_csv(D/"performance.csv",index=False)
    pd.DataFrame(selected).to_csv(D/"selection.csv",index=False)
    pd.DataFrame(scorebands("external")+scorebands("test")).to_csv(D/"matched.csv",index=False)
    episodes()
    monthly()
    print("Completed full-event, direction, entry and attribution diagnostics",flush=True)

if __name__=="__main__":
    run()
