"""Separate post-decision review. No selection, retuning or change to accounting."""
from run8 import *
from fit8 import label,TARGETS
from qlib.contrib.evaluate import risk_analysis
DIAGNOSTICS=HOME/"diagnostics"
DIAGNOSTICS.mkdir(exist_ok=True)
def actual(tag):
    ref=source(tag)
    p=pd.concat([pd.read_parquet(MODEL/f/"prediction.parquet") for f,conf in FOLDS.items() if conf[3]==tag],ignore_index=True)
    assert p.t.is_monotonic_increasing and not p.sym.eq(CASE).any()
    y=np.full((len(p),8),np.nan)
    right=WINS[tag][1]
    for symbol,ix in p.groupby("sym",sort=False).indices.items():
        a=bars(ref,symbol)[:right-START[ref]]
        i=ix[p.t.to_numpy()[ix]+74<right]
        if not len(i): continue
        with np.errstate(invalid="ignore",divide="ignore"):
            y[i]=label(a,p.t.to_numpy()[i]-START[ref])
    report=[]
    for j,(s,sign) in enumerate([("S",-1),("L",1)]):
        for k,field in enumerate(TARGETS):
            name=field+s
            values=y[:,4*j+k]
            p["actual_"+name]=values
            mask=np.isfinite(values)
            for group,keep in (("all",mask),("pay",mask&(p.pred.to_numpy()*sign>=.0005)),("selected",mask&p["Switch"+s].ne(0).values)):
                obs=pd.Series(values[keep])
                forecast=p.loc[keep,name].reset_index(drop=True)
                if len(obs)<2: continue
                early=forecast>=0
                report.append(dict(tag=tag,side=s,target=field,pool=group,n=len(obs),pred=forecast.mean(),
                    obs=obs.mean(),ic=obs.corr(forecast,method="spearman") if forecast.nunique()>1 else np.nan,
                    mae=(forecast-obs).abs().mean(),naive=obs.abs().mean(),sign_match=(early==(obs>=0)).mean(),
                    keep=early.mean(),pos=obs[early].mean(),neg=obs[~early].mean(),
                    vs_early=-obs.where(~early,0).mean(),vs_late=obs.where(early,0).mean()))
    p.to_parquet(DIAGNOSTICS/f"{tag}_observed.parquet",index=False)
    return report
def split(tag):
    metrics=[]
    for a,c in COMPARE:
        folder=OUT if a.startswith("Exit") else RESULT
        for mode in ("trades","stress"):
            x=pd.read_parquet(RESULT/tag/f"{a}_{mode}.parquet")
            y=pd.read_parquet(folder/tag/f"{c}_{mode}.parquet")
            m=x.merge(y,on=SYMT,how="outer",suffixes=("_a","_b"),indicator=True,validate="one_to_one")
            both=m["_merge"]=="both"
            for k in ("qty","side"):
                np.testing.assert_array_equal(m.loc[both,k+"_a"],m.loc[both,k+"_b"])
            changed=both&((m.enter_a!=m.enter_b)|(m.leave_a!=m.leave_b))
            z=(m.pnl_a.fillna(0)-m.pnl_b.fillna(0))
            r=dict(tag=tag,model=a,baseline=c,variant=mode,common=int(both.sum()),changed=int(changed.sum()),
                   one_sided=int((~both).sum()),improved=int((changed&(z>0)).sum()))
            for k in ("price","funding","fees","penalty","pnl"):
                r[k]=((x[k].sum()-y[k].sum())/CASH)*(-1 if k in ("fees","penalty") else 1)
            np.testing.assert_allclose([r["price"]+r["funding"]+r["fees"]+r["penalty"],z.sum()/CASH],r["pnl"],atol=1.e-10)
            metrics.append(r)
    return metrics

def money(tag):
    records=[]
    df=pd.read_csv(RESULT/(tag+".csv"))
    for r in df.itertuples():
        c=pd.read_csv(RESULT/tag/f"{r.key}_daily.csv")
        q=risk_analysis(c.net,N=365,freq=None,mode="sum").risk
        np.testing.assert_allclose([q["mean"]*len(c),q.information_ratio],[r.ret,r.sharpe_daily],atol=1e-10)
        records.append(dict(tag=tag,key=r.key,**q.to_dict()))
    return records
if __name__=="__main__":
    require(SPEC,PRED,LOCK,DONE)
    assert (RESULT/"final.csv").is_file()
    for name,func in [("pairs",split),("quality",actual),("qlib",money)]:
        table=pd.DataFrame([r for tag in TAGS for r in func(tag)])
        table.to_csv(DIAGNOSTICS/(name+".csv"),index=False)
        print(name,len(table),flush=True)
