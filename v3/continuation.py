"""Post-review, diagnostic-only 24h long continuation study. Never fed to the main release."""
import importlib.metadata
from unittest.mock import patch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from common import *
import lightgbm as lgb
from panels import BASIC,read,FOLDS
from learners import impute,standard,transform
from run_experiment import DESIGN,DEVELOP,EVALUATION

DEST=OUT/"diagnostics"/"continuation"
DEST.mkdir(parents=True,exist_ok=True)
KEYS=["all","logit","boost"]
PARAMS=dict(objective="binary",num_leaves=8,min_data_in_leaf=100,learning_rate=.05,lambda_l2=12,
            num_threads=4,deterministic=True,force_col_wise=True,seed=SEED,verbosity=-1)
META=["sym","t","px","amount","vol288","depth"]


def spaced(x):
    assert x.t.is_monotonic_increasing
    chosen=[]
    for sym,loc in x.groupby("sym",observed=True).indices.items():
        times=x.t.values[loc]
        i=0
        while i<len(loc):
            chosen.append(loc[i])
            i=np.searchsorted(times,times[i]+DAY)
    return x.iloc[sorted(chosen)].reset_index(drop=True)


def registered(tag):
    x=spaced(read(tag,types=("interest",)))
    assert (x.sym.eq(CASE)==(tag=="case")).all()
    return x


def labels(x,tag):
    src=history.panel(tag)
    origin=history.start(src)
    y=np.full(len(x),np.nan)
    for name,loc in x.groupby("sym",observed=True).indices.items():
        if not len(loc):
            continue
        prices=history.bars(src,name)[:,history.VW].astype(float)
        i=x.t.to_numpy()[loc]+2-origin
        use=i+DAY<len(prices)
        a=i[use]
        ok=(prices[a]>0)&(prices[a+DAY]>0)
        y[loc[use][ok]]=prices[a[ok]+DAY]/prices[a[ok]]-1
    return y


def fit(z,fold):
    first=FOLDS[fold][0]
    train=z[(z.t+DAY+3<=first-DAY)&z.outcome.notna()].copy()
    assert not train.sym.eq(CASE).any() and train.t.max()+2*DAY+3<=first
    a=train[BASIC].to_numpy(dtype="float32")
    y=(train.outcome>=.2).values.astype(int)
    stats=standard(a)
    u=transform(a,stats).astype(float)
    model=LogisticRegression(C=.01,max_iter=2000,random_state=SEED).fit(u,y)
    assert model.n_iter_[0]<2000
    v=impute(a,stats[0])
    tree=lgb.train(PARAMS,lgb.Dataset(v,label=y,feature_name=BASIC),num_boost_round=60)
    tree.save_model(str(DEST/(fold+".txt")))
    np.savez(DEST/(fold+".npz"),stats=stats,beta=model.coef_,intercept=model.intercept_)
    cuts=dict(logit=float(np.quantile(model.predict_proba(u)[:,1],.9)),
              boost=float(np.quantile(tree.predict(v,num_threads=4),.9)))
    meta=dict(fold=fold,n=len(train),prevalence=float(y.mean()),through=int(train.t.max()+DAY+3),**cuts)
    return model,tree,stats,meta


def estimate(x,model,tree,stats,meta):
    f=x[META].copy()
    a=x[BASIC].to_numpy(dtype="float32")
    f["logit"]=model.predict_proba(transform(a,stats).astype(float))[:,1]
    f["boost"]=tree.predict(impute(a,stats[0]),num_threads=4)
    for name in ["logit","boost"]:
        f[name+"_cut"]=meta[name]
    f["all"]=1.
    f["all_cut"]=0.
    f["prior"]=meta["prevalence"]
    f["fold"]=meta["fold"]
    return f


def generate():
    parts=[]
    for tag in ("init","train","valid"):
        x=registered(tag)
        x["outcome"]=labels(x,tag)
        parts.append(x)
    z=pd.concat(parts,ignore_index=True)
    assert z.t.max()<WINS["test"][0]
    validation=[]
    details=[]
    for fold,(start,finish) in FOLDS.items():
        model,tree,stats,meta=fit(z,fold)
        details.append(meta)
        if fold!="frozen":
            validation.append(estimate(z[(z.t>=start)&(z.t<finish)],model,tree,stats,meta))
    pd.DataFrame(details).to_csv(DEST/"training.csv",index=False)
    v=pd.concat(validation,ignore_index=True)
    assert len(v)==len(parts[-1])
    for tag in ("valid","test","case"):
        f=v if tag=="valid" else estimate(registered(tag),model,tree,stats,meta)
        f.to_parquet(DEST/(tag+"_scores.parquet"),index=False)
    paths=[ROOT/"continuation.md",ROOT/"continuation.py",EVALUATION,DEST/"training.csv",
           *sorted(DEST.glob("*.txt")),*sorted(DEST.glob("*.npz")),*sorted(DEST.glob("*_scores.parquet"))]
    seal(DEST/"predictions.sha256",paths)


def run():
    rows=[]
    metrics=[]
    for tag in ("valid","test","early","qlib","case"):
        a,b=WINS[tag]
        scores=pd.read_parquet(DEST/(("test" if tag in ("qlib","early") else tag)+"_scores.parquet"))
        x=scores[(scores.t>=a)&(scores.t<b)].copy()
        x=x.reset_index(drop=True)
        y=labels(x,tag)
        known=np.isfinite(y)&(x.t+DAY+3<b)
        hit=(y>=.2)
        folder=DEST/tag
        folder.mkdir(exist_ok=True)
        outcome=x.assign(outcome=np.where(known,y,np.nan))
        outcome.to_csv(folder/"outcomes.csv",index=False)
        for key in KEYS:
            active=x[key]>x[key+"_cut"]
            observed=known&active
            r=dict(tag=tag,key=key,events=len(x),known=int(known.sum()),positive=int(hit[known].sum()),
                   base=float(hit[known].mean()),selected=int(observed.sum()),
                   precision=float(hit[observed].mean()) if observed.any() else np.nan)
            p=x.loc[known,key if key!="all" else "prior"]
            truth=hit[known].astype(int)
            if len(np.unique(truth))==2 and key!="all":
                r.update(auc=roc_auc_score(truth,p),ap=average_precision_score(truth,p))
            r["brier"]=brier_score_loss(truth,p)
            metrics.append(r)
            ev=x.loc[active,META].copy()
            ev["side"]=1
            ev["priority"]=x.loc[active,key]
            ev=ev.sort_values(["t","priority","sym"],ascending=[True,False,True]).reset_index(drop=True)
            orders,skips=ledger.plan(ev,(a,b),DAY)
            # Limit the no-barrier marking convention to this independent 24h analysis.
            with patch.object(ledger,"BAND",np.inf):
                z,c,m=ledger.replay(tag,orders,DAY,case=tag=="case")
                h,d,e=ledger.replay(tag,orders,DAY,shock=True,case=tag=="case")
            if len(z):
                assert (z.leave-z.enter==DAY).all() and z.side.eq(1).all()
            rec=ledger.describe(z,c,m)
            rec.update(tag=tag,key=key,signals=int(active.sum()),stress=ledger.daily(d).sum(),stress_miss=len(e),
                       stress_dd=d.drawdown.min(),penalty=z.penalty.sum()/ledger.CASH if len(z) else 0.,**skips)
            if tag=="test":
                rec.update(inference.evaluate(z,c))
                factors=pd.read_csv(OUT/"market.csv",index_col=0,parse_dates=True)
                beta=market.regress(ledger.daily(c),factors)
                beta["factor_n"]=beta.pop("n")
                rec.update(beta)
            rows.append(rec)
            c["stress"]=d.pnl
            for name,u in [("orders",orders),("trades",z),("5m",c),("stress",h)]:
                u.to_parquet(folder/(key+"_"+name+".parquet"),index=False)
            print(tag,key,len(z),rec["ret"],rec["stress"],flush=True)
    results=pd.DataFrame(rows)
    mask=results.tag=="test"
    results.loc[mask,"holm"]=inference.holm(results.loc[mask,"raw"])
    results["eligible"]=False
    results.to_csv(DEST/"exploratory.csv",index=False)
    pd.DataFrame(metrics).to_csv(DEST/"classification.csv",index=False)
    (DEST/"sklearn.version").write_text(importlib.metadata.version("scikit-learn"))


if __name__=="__main__":
    assert digest(ROOT/"continuation.md")== (ROOT/"continuation.sha256").read_text().strip().lower()
    for lock in (DESIGN,DEVELOP,EVALUATION):
        verify(lock)
    generate()
    verify(DEST/"predictions.sha256")
    run()
