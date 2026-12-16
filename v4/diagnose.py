"""Secondary diagnostic analyses. No call from the training or admission paths."""
from base import *
from targets import HOLD,responses,load_events
from stages import STAGES
from learn import NAMES,read_scores
from sklearn.metrics import roc_auc_score,average_precision_score
from controls import suspected_windows
from experiment import FINAL,METHOD

D=OUT/"diagnostics"
D.mkdir(exist_ok=True)
CASH=ledger.CASH


def anchored(sym,x,prior,left,right):
    """Ex-post labels on an hourly grid, not an adapted signal or trading policy."""
    a=bars("recent",sym)
    t=np.arange(left+11,right-DAY-3,12,dtype=int)
    if not len(t):
        return []
    v=a[:,VW]
    c=a[:,C].astype(float)
    q=a[:,Q]
    i=t+2
    hours=np.cumsum(np.r_[0.,np.nan_to_num(q.astype(float))])
    count=np.cumsum(np.r_[0,((c>0)&np.isfinite(c)).astype(int)])
    marks=np.cumsum(np.r_[0,np.isfinite(v).astype(int)])
    ok=(count[t+1]-count[t+1-DAY]==DAY)&(q[t]>0)
    ok&=(marks[i+DAY+1]-marks[i]==DAY+1)
    ok&=v[i+DAY]>=v[i].astype(float)*1.5
    result=[]
    earliest=left
    for tick0 in t[ok]:
        if tick0<earliest:
            continue
        earliest=tick0+DAY
        buy=tick0+2
        target=float(v[buy+DAY])/float(v[buy])-1
        moved=np.flatnonzero(c[buy:buy+143]>=1.2*float(v[buy]))
        last=tick0+144 if not len(moved) else buy+int(moved[0])
        prev=prior[(prior>=tick0)&(prior<=last)]
        group=x[(x.t>=tick0)&(x.t<=last)]
        first=group.t.iloc[0] if len(group) else np.nan
        baseline=prev[0] if len(prev) else np.nan
        result.append(dict(sym=sym,t=tick0,anchor=date(tick0+1),end=last,ret=target,
                    liquid=hours[tick0+1]-hours[tick0-11]>=1.e6 and q[tick0]>=5.e4,
                    new=first,prior=baseline,stage=int(group.stage.iloc[0]) if len(group) else -1,
                    lead_min=5*(baseline-first),selected_E=group.E.gt(0).any(),selected_G=group.G.gt(0).any()))
    return result


def episodes():
    v3=pd.read_parquet(V3/"cohort.parquet",columns=["sym","t","tag"])
    rows=[]
    coverage=[]
    for tag in ("test","case"):
        old_times=v3[v3.tag==tag].groupby("sym",observed=True).t.apply(lambda x:x.to_numpy()).to_dict()
        new=read_scores(tag)
        candidates=set(old.names("test"))&set(names("recent"))-EXCLUDE-{"BTCUSDT","ETHUSDT",CASE}
        if tag=="case":
            candidates={CASE}
        for s in sorted(candidates):
            rows.extend(anchored(s,new.loc[new.sym==s],old_times.get(s,np.array([],int)),*WINS[tag]))
    tab=pd.DataFrame(rows)
    tab.to_csv(D/"episodes.csv",index=False)
    for sample,g in [("all",tab[tab.sym!=CASE]),("liquid",tab[(tab.sym!=CASE)&tab.liquid]),("case",tab[tab.sym==CASE])]:
        coverage.append(dict(sample=sample,n=len(g),coins=g.sym.nunique(),prior=g.prior.count(),new=g.new.count(),
            either=(g.prior.notna()|g.new.notna()).sum(),both=g.lead_min.count(),earlier=g.lead_min.gt(0).sum(),
            later=g.lead_min.lt(0).sum(),median_minutes=g.lead_min.median() if g.lead_min.notna().any() else np.nan,
            selected_E=g.selected_E.sum(),selected_G=g.selected_G.sum()))
    pd.DataFrame(coverage).to_csv(D/"coverage.csv",index=False)


def metrics(tag):
    src=panel(tag)
    s=read_scores(tag)
    l,r=WINS[tag]
    y,_=responses(s,src,r)
    x=pd.concat([s,y],axis=1)
    x=x.loc[x.t+DAY+3<r].copy()
    x.to_parquet(D/f"{tag}_labels.parquet",index=False)
    rows=[]
    names=list(enumerate(STAGES))+[(-1,"all")]
    for stage,name in names:
        z=x if stage<0 else x.loc[x.stage==stage]
        f=z[z.ret.notna()].copy()
        if f.empty:
            continue
        d=dict(tag=tag,stage=name,registered=len(z),known=len(f),coins=f.sym.nunique(),r4=f.ret4.mean(),
               sustained=f.ret.ge(.20).mean(),hit=f.top.ge(.20).mean(),big=f.ret.ge(.50).mean(),
               reversal=((f.top>=.20)&(f.ret<=0)).mean(),adverse=f.bottom.le(-.15).mean(),
               c05=f.ret.le(f.q05).mean(),c50=f.ret.le(f.q50).mean(),c95=f.ret.le(f.q95).mean())
        for q,col in ((.05,"q05"),(.50,"q50"),(.95,"q95")):
            gap=f.ret-f[col]
            d["pin"+col]=np.maximum(q*gap,(q-1)*gap).mean()
        for cutoff,col in ((.2,"u20"),(.5,"u50")):
            label=f.ret.ge(cutoff)
            d[col+"_mean"]=f[col].mean()
            d[col+"_brier"]=((label.astype(float)-f[col])**2).mean()
            if 0<label.sum()<len(f):
                d[col+"_ap"]=average_precision_score(label,f[col])
                d[col+"_auc"]=roc_auc_score(label,f[col])
        rows.append(d)
    picks=[]
    known=x[x.ret.notna()].copy()
    if len(known):
        known["week"]=(known.t-l)//(7*DAY)
        known["bin"]=pd.cut(known.vol288,[-np.inf,.15,.30,.60,np.inf],labels=False)
        for key in ["E","F","G","I","J"]:
            flag=known[key].gt(0)
            mask=known.stage.isin(dict(E=[0,1],F=[0,1,2],G=[0,1,2],I=[0],J=[1,2])[key])
            population=known.loc[mask].copy()
            chosen=known.loc[flag]
            if not len(chosen):
                continue
            population["hit"]=population.ret.ge(.20)
            mixed=population.groupby(["week","bin","stage"]).hit.transform("mean")
            picks.append(dict(tag=tag,key=key,base_n=len(population),chosen=len(chosen),
               base=population.hit.mean(),matched=mixed.loc[chosen.index].mean(),
               wins=chosen.ret.ge(.20).sum(),rate=chosen.ret.ge(.20).mean(),
               big=chosen.ret.ge(.50).mean(),high=chosen.top.ge(.20).mean(),
               low=chosen.bottom.le(-.15).mean(),avg=chosen.ret.mean(),median=chosen.ret.median()))
    return rows,picks


def decompose(z,cost):
    ticket=z.nominal+z.p1*z.qty
    full=z.price+z.funding-z.fees-cost*ticket
    return np.where(z.anomaly,np.minimum(-z.nominal,full),full).sum()/CASH


def attribution():
    rows=[]
    months=[]
    assets=[]
    exits=[]
    for tag in ("valid","test","external","case"):
        for k in NAMES:
            d=pd.read_csv(OUT/tag/f"{k}_daily.csv")
            monthly=d.groupby(d.date.str[:7])[["net","btc_net","stress"]].sum()
            months.append(monthly.assign(tag=tag,key=k).reset_index())
            z=pd.read_parquet(OUT/tag/f"{k}_trades.parquet")
            if not len(z):
                continue
            shock=pd.read_parquet(OUT/tag/f"{k}_stress.parquet")
            net=z.pnl.sort_values(ascending=False)
            group=z.groupby("sym").agg(n=("pnl","size"),net=("pnl","sum"),funding=("funding","sum"),
                                  price=("price","sum"),cost=("fees","sum"),penalty=("penalty","sum"))
            assets.append(group.assign(tag=tag,key=k).reset_index())
            rows.append(dict(key=k,tag=tag,peak=z.pnl.max(),worst=z.pnl.min(),drop1=net.iloc[1:].sum()/CASH,
                       drop5=net.iloc[5:].sum()/CASH,drop10=net.iloc[10:].sum()/CASH,profitable=(monthly.net>0).sum(),
                       months=len(monthly),early=z.early.mean(),cost=decompose(z,.001),delay=decompose(shock,-.001),
                       avg_bp=1e4*net.sum()/z.nominal.sum(),fee0=z.fees.sum(),gross=z.price.sum(),carry=z.funding.sum(),
                       charged=z.penalty.sum(),realized=z.pnl.sum()))
            if k in "GKL":
                dur=(z.leave-z.enter)*5
                exits.append(dict(key=k,tag=tag,count=len(dur),mean=dur.mean(),median=dur.median(),
                         by3=dur.le(180).mean(),by6=dur.le(360).mean(),by12=dur.le(720).mean(),full=dur.eq(1440).mean()))
    pd.DataFrame(rows).to_csv(D/"sensitivity.csv",index=False)
    pd.DataFrame(exits).to_csv(D/"duration.csv",index=False)
    pd.concat(months,ignore_index=True).to_csv(D/"months.csv",index=False)
    pd.concat(assets,ignore_index=True).to_csv(D/"assets.csv",index=False)


def main():
    assert (OUT/"final.csv").exists()
    assert digest(ROOT/"diagnostic_plan.md")== (ROOT/"diagnostic_plan.sha256").read_text().strip().lower()
    verify(METHOD)
    verify(FINAL)
    m=[]
    p=[]
    for t in ("valid","test","external","qlib","case"):
        a,b=metrics(t)
        m+=a
        p+=b
        print(t,len(a),len(b),flush=True)
    pd.DataFrame(m).to_csv(D/"stage_metrics.csv",index=False)
    pd.DataFrame(p).to_csv(D/"selection.csv",index=False)
    attribution()
    episodes()


if __name__=="__main__":
    main()
