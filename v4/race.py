"""Post-hoc competing barriers. Never used to amend primary decisions."""
from base import *
import learn,book,experiment
from targets import load_events,HOLD,GUARD
from controls import worst,suspected_windows
from sklearn.metrics import average_precision_score,roc_auc_score
import xgboost as xgb

R=OUT/"diagnostics"/"race"
R.mkdir(parents=True,exist_ok=True)


def outcomes(z,src,right):
    y=np.full((len(z),3),np.nan)
    for sym,loc in z.groupby("sym",observed=True,sort=False).indices.items():
        ix=loc[z.t.values[loc]+DAY+3<=right]
        if not len(ix):
            continue
        a=bars(src,sym)
        for j in range(0,len(ix),500):
            ids=ix[j:j+500]
            start=z.t.values[ids]+2-START[src]
            path=start[:,None]+np.arange(DAY)
            v=a[start,VW].astype(float)
            c=a[path,C].astype(float)
            end=a[start+DAY,VW].astype(float)
            valid=(v>0)&(end>0)&(c>0).all(axis=1)&(a[path,VW]>0).all(axis=1)
            up=c>=v[:,None]*1.2
            dn=c<=v[:,None]*(1-GUARD)
            u=np.where(up.any(axis=1),up.argmax(axis=1),HOLD)
            d=np.where(dn.any(axis=1),dn.argmax(axis=1),HOLD)
            race=np.where(u<d,1,np.where(d<u,2,0))
            survive=(u<d)&(d==DAY)&(end>=1.2*v)
            y[ids[valid]]=np.column_stack([race,survive,d<DAY])[valid]
    return y


def train_all():
    meta=[]
    for src in START:
        x=load_events(src)
        labels=pd.read_parquet(STORE/f"{src}_development.parquet")
        assert np.array_equal(x.t.iloc[:len(labels)],labels.t)
        assert np.array_equal(x.sym.iloc[:len(labels)],labels.sym)
        answers=outcomes(x.iloc[:len(labels)],src,END[src])
        for fold,(source,begin,end,tag) in learn.FOLDS.items():
            if src!=source:
                continue
            folder=R/fold
            folder.mkdir(exist_ok=True)
            config=json.loads((MODELS/fold/"design.json").read_text())
            first,last,split=config["first"],config["last"],config["split"]
            cols=config["cols"]
            idx=np.flatnonzero((labels.t+2*DAY+3<=split)&labels.ret.notna())
            assert len(idx)==config["n"] and np.isfinite(answers[idx]).all()
            assert x.t.iloc[idx].max()+2*DAY+3<=split
            med=np.load(MODELS/fold/"fill.npy")
            train=learn.impute(x.iloc[idx][cols].to_numpy("float32"),med)
            y=answers[idx]
            future=x.loc[(x.t>=split)&(x.t<last)].copy()
            future["case"]=False
            if fold=="frozen":
                future=pd.concat([future,load_events(src,case=True).assign(case=True)],ignore_index=True)
            future=future.reset_index(drop=True)
            pred=learn.impute(future[cols].to_numpy("float32"),med)
            m=xgb.XGBClassifier(n_estimators=72,max_depth=3,learning_rate=.055,min_child_weight=75,
                  reg_lambda=15,tree_method="hist",max_bin=64,n_jobs=4,random_state=SEED,objective="multi:softprob")
            m.fit(train,y[:,0].astype(int))
            m.save_model(folder/"barrier.ubj")
            result=future[learn.META+["case"]].copy()
            result["fold"]=fold
            result[["neither","up_first","down_first"]]=m.predict_proba(pred)
            for name,n in [("survive",1),("loss",2)]:
                tree=learn.make(train,y[:,n],cols,"binary")
                tree.save_model(str(folder/(name+".txt")))
                result[name]=tree.predict(pred,num_threads=4)
            edge=.20*result.up_first-.15*result.down_first
            rel=result.survive/np.maximum(1e-9,result.survive+result.loss)
            pool=result.stage.lt(3)
            cal=pool&(result.t<first)&~result.case
            high=float(result.survive[cal].median())
            ok=pool&result.survive.ge(high)
            mcut=max(0.,float(edge[cal].quantile(.9)))
            ncut=float(rel[ok&cal].quantile(.9))
            result["M"]=np.where(pool&(edge>mcut),edge,0.)
            result["N"]=np.where(ok&(rel>ncut),rel,0.)
            result[result.t>=first].to_parquet(folder/"scores.parquet",index=False)
            meta.append(dict(fold=fold,training=len(idx),calibration=int(cal.sum()),mcut=mcut,ncut=ncut,
                             min_survival=high))
            print(fold,len(idx),flush=True)
    pd.DataFrame(meta).to_csv(R/"fit.csv",index=False)
    files=[ROOT/"race.py",ROOT/"race.md",R/"fit.csv",experiment.FINAL]
    for fold in learn.FOLDS:
        files+=list((R/fold).glob("*"))
    seal(R/"locked.sha256",files)


def run():
    verify(R/"locked.sha256")
    all_rows=[]
    results=[]
    extra=suspected_windows()
    for tag in ("valid","test","external","early","qlib","case"):
        ref="test" if tag in ("early","qlib","case") else tag
        f=pd.concat([pd.read_parquet(R/k/"scores.parquet") for k,spec in learn.FOLDS.items() if spec[3]==ref],ignore_index=True)
        l,r=WINS[tag]
        f=f.loc[f.case.eq(tag=="case")&f.t.between(l,r-1)].reset_index(drop=True)
        assert f.sym.eq(CASE).eq(tag=="case").all() and f.t.is_monotonic_increasing
        y=outcomes(f,panel(tag),r)
        mask=f.stage.lt(3).values&np.isfinite(y[:,0])&(f.t.values+DAY+3<r)
        for key in ["all","M","N"]:
            chosen=mask if key=="all" else mask&f[key].gt(0).values
            w=y[chosen]
            metrics=dict(tag=tag,key=key,n=len(w))
            if len(w):
                metrics.update(first=(w[:,0]==1).mean(),down=(w[:,0]==2).mean(),
                       neither=(w[:,0]==0).mean(),sustained=w[:,1].mean(),stopped=w[:,2].mean())
            if key!="all":
                target=(y[mask,0]==1) if key=="M" else y[mask,1]
                pred=f.loc[mask,"up_first" if key=="M" else "survive"]
                if len(np.unique(target))==2:
                    metrics.update(auc=roc_auc_score(target,pred),ap=average_precision_score(target,pred))
                rec,z,c=book.run(f,key,tag,R)
                if tag in ("test","external"):
                    rec.update(experiment.inference_row(z,c,l))
                    beta=market.regress(ledger.daily(c),pd.read_csv(OUT/(tag+"_factors.csv"),index_col=0,parse_dates=True))
                    beta["factor_n"]=beta.pop("n")
                    rec.update(beta)
                    rec.update(worst(z,extra))
                all_rows.append(rec)
                print(tag,key,rec["n"],rec["ret"],flush=True)
            results.append(metrics)
    summary=pd.DataFrame(all_rows)
    for tag in ("test","external"):
        use=summary.tag.eq(tag)
        p=summary.loc[use,"raw"]
        earlier=pd.read_csv(OUT/(tag+".csv"))
        summary.loc[use,"holm"]=inference.holm(p)
        summary.loc[use,"pooled"]=inference.holm(np.r_[earlier.raw,p])[-2:]
    summary["admitted"]=False
    summary.to_csv(R/"exploratory.csv",index=False)
    pd.DataFrame(results).to_csv(R/"hits.csv",index=False)


if __name__=="__main__":
    assert (ROOT/"race.sha256").read_text().strip().lower()==digest(ROOT/"race.md")
    experiment.check()
    if "replay" not in sys.argv:
        train_all()
    run()
