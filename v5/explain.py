"""Post-hoc score interpretation only. No ranking here ever enters a book."""
from context import *
from tail_check import statistic,concordance
from sklearn.metrics import roc_auc_score

D=OUT/"diagnostics"

def explain(tag):
    x=pd.read_parquet(D/(tag+"_labelled.parquet"))
    x=x[x.ret.notna()]
    left,right=WINS[tag]
    weights=np.random.default_rng(SEED+95)
    n=int(np.ceil((right-left)/(7*DAY)))
    w=weights.multinomial(n,np.full(n,1./n),size=20000).astype(float)
    reports=[]
    bands=[]
    for pool,rows in [("all",x),("breakout",x[x.stage<2])]:
        z=rows[rows.ret.abs()>=.20].copy()
        week=((z.t.values-left)//(7*DAY)).astype(int)
        y=z.ret.values>=.20
        scores={"Split":z.d.values,"Temporal":z.nd.values,"Mix":.5*(z.nd.values+z.d.values),
                "Direct":z.q.values,"neg_direct":-z.q.values,"neg_vol":-z.v.values,"neg_realized":-z.vol288.values}
        # Within-stage and event-probability decile, only two-sided groups contribute pairs.
        cuts=rows.groupby(["fold","stage"]).v.transform(lambda v:pd.qcut(v,q=10,labels=False,duplicates="drop"))
        z["bin"]=cuts.loc[z.index]
        groups=list(z.groupby(["fold","stage","bin"]).indices.values())
        conds={}
        for name,score in scores.items():
            obs=roc_auc_score(y,score)
            part=concordance(score,y,week,n)
            sample=statistic(part,w)
            np.testing.assert_allclose(obs,statistic(part,np.ones((1,n)))[0])
            good,total=0.,0
            for loc in groups:
                m=y[loc].sum()
                k=m*(len(loc)-m)
                if k>0:
                    good+=roc_auc_score(y[loc],score[loc])*k
                    total+=k
            conds[name]=(obs,sample,good/total)
        for name,(value,sim,within) in conds.items():
            gap=value-conds["Split"][0]
            lo,hi=np.nanquantile(sim-conds["Split"][1],[.025,.975])
            reports.append(dict(tag=tag,pool=pool,method=name,n=len(y),up=y.sum(),auc=value,within=within,
                 difference_vs_split=gap,lo=lo,hi=hi,comparisons=total))
        if pool=="all":
            tmp=rows.copy()
            tmp["band"]=pd.qcut(tmp.d,q=10,labels=False,duplicates="drop")
            for group,f in tmp.groupby("band"):
                a=f[f.ret.abs()>=.20]
                bands.append(dict(tag=tag,band=group+1,n=len(f),tails=len(a),rate=len(a)/len(f),
                   up=f.ret.ge(.20).mean(),down=f.ret.le(-.20).mean(),extreme=f.ret.ge(.50).mean(),
                   actual_positive=a.ret.gt(0).mean(),predicted_positive=a.d.mean(),median=f.ret.median(),
                   mean=f.ret.mean(),stopped=f.stopped.mean(),v=f.v.mean(),d=f.d.mean()))
    return reports,bands


if __name__=="__main__":
    checks=[]
    band=[]
    for tag in ("external","test"):
        vals,rows=explain(tag)
        checks+=vals
        band+=rows
    pd.DataFrame(checks).to_csv(D/"score_controls.csv",index=False)
    pd.DataFrame(band).to_csv(D/"direction_bands.csv",index=False)
    print("Interpretation controls",len(checks),"bands",len(band))
