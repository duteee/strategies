"""Causal estimators, thresholds learned strictly inside each training fold, and a fixed trading action."""
from pathlib import Path
import json
from common import *
from panels import COLUMNS, FULL, NAMES, FOLDS, CUTOFF, read, train_frame, aligned
import lightgbm as lgb

TREE_KEYS=("P","T","I","X","D0","D1")
FIXED=("A","B","C","L")
PARAMS=dict(objective="regression",num_leaves=12,min_data_in_leaf=400,
            learning_rate=.055,lambda_l2=12.,max_bin=63,num_threads=4,seed=SEED,
            deterministic=True,force_col_wise=True,verbosity=-1)
COST=.001
ROUNDS=72
QSTEPS=4
QROUNDS=45


def calibration(y,rl=False):
    # Train-only percentile. No hindsight ranks or per-day quota in the deployed rule.
    level=np.percentile(y if rl else np.abs(y),CUTOFF)
    return max(0. if rl else .003,float(level))


def standard(x):
    x=np.asarray(x,dtype=np.float32)
    median=np.nanmedian(x,axis=0)
    median=np.nan_to_num(median)
    q1,q3=np.nanpercentile(x,[25,75],axis=0)
    denom=(q3-q1)/1.349
    scale=np.where(denom>1e-6,denom,np.nanstd(x,axis=0))
    scale=np.where(scale>1e-6,scale,1.)
    return np.stack([median,scale]).astype('float32')


def transform(x,stats):
    y=np.clip((np.asarray(x,dtype=np.float32)-stats[0])/stats[1],-8,8)
    # Train median for unobserved numeric fields plus source availability flags.
    return np.nan_to_num(y,copy=False)


def thin(x,key):
    if key in ("D0","D1"):
        return x.use_book.eq(1).to_numpy()
    return np.ones(len(x),bool)


def fit_mask(x,key):
    mask=thin(x,key)
    if key in ("X","D0","D1","R","N","Q"):
        mask=mask & x.x_coverage.eq(1).to_numpy()
    return mask


def fit_rows(x,fold):
    cutoff=FOLDS[fold][0]-DAY
    chronological=x.t.to_numpy()+HOLD+3<=cutoff
    ok=chronological & x[["y1","y4","ratio1","ratio4"]].notna().all(axis=1).to_numpy()
    train=x[ok].reset_index(drop=True)
    assert train.t.max()+HOLD+3<=cutoff and CASE not in set(train.sym)
    assert len(train)>20000
    return train,int(chronological.sum()-ok.sum())


def impute(x,medians):
    # No test-time statistics. Keep the explicit source availability flags.
    return np.where(np.isfinite(x),x,medians).astype("float32",copy=False)


def next_state(t,sym):
    keys=pd.MultiIndex.from_arrays([sym,t])
    assert not keys.has_duplicates
    return keys.get_indexer(pd.MultiIndex.from_arrays([sym,t+12]))


def continuation(previous,ix,ratio):
    # If a coin is out of the event universe at the next decision, exit.
    active=ix>=0
    val=np.zeros(len(ix))
    val[active]=ratio[active]*np.maximum(previous[ix[active]]+2*COST,0)
    return val


def new_tree(x,labels,names,rounds):
    ds=lgb.Dataset(x,feature_name=names,label=labels)
    return lgb.train(PARAMS,ds,num_boost_round=rounds)


def fit_q(z,base,states):
    # State is a currently eligible asset and elapsed time. Action values compare carrying
    # the side for one more hour vs immediate exit. The terminal step has no continuation.
    # Previously charged closing and reopening costs are removed when staying invested.
    a=z[FULL].to_numpy(dtype="float32")
    medians=np.nan_to_num(np.nanmedian(a,axis=0))
    np.save(base/"Q_fill.npy",medians)
    a=impute(a,medians)
    # Match against the complete historical feature stream, including rows without
    # a later price label. Missing future labels must not dictate whether to stop.
    lookup=pd.MultiIndex.from_arrays([states.sym,states.t])
    assert not lookup.has_duplicates
    j=lookup.get_indexer(pd.MultiIndex.from_arrays([z.sym,z.t+12]))
    obs=impute(states[FULL].to_numpy(dtype="float32"),medians)
    r=z.y1.to_numpy()
    ratio=z.ratio1.to_numpy()
    initial=[]
    for side in (1,-1):
        now=side*r-COST*(1+ratio)
        previous=None
        for remaining in range(1,QSTEPS+1):
            reward=now.copy()
            if previous is not None:
                reward=reward+continuation(previous,j,ratio)
            model=new_tree(a,np.clip(reward,-.2,.2),FULL,QROUNDS)
            model.save_model(str(base/f"Q_{side}_{remaining}.txt"))
            if remaining<QSTEPS:
                previous=model.predict(obs,num_threads=4)
        initial.append(model.predict(a,num_threads=4))
    return calibration(np.maximum(*initial),True)


def fit_arm(z,key,base,states=None):
    use=fit_mask(z,key)
    assert use.sum()>3000
    names=COLUMNS[key]
    y=np.clip(z.y4.values[use],-.2,.2)
    if key=="Q":
        return fit_q(z.loc[use],base,states)
    if key=="N":
        import deep
        return deep.fit(z.loc[use],base)
    a=z.loc[use,names].to_numpy(dtype="float32")
    if key=="R":
        stats=standard(a)
        x=transform(a,stats).astype(float)
        mu=x.mean(axis=0)
        x-=mu
        ridge=np.linalg.solve((x.T@x)+np.eye(x.shape[1])*(.02*len(x)),x.T@(y-y.mean()))
        offset=float(y.mean()-mu@ridge)
        np.savez(base/"R.npz",stats=stats,coef=ridge,offset=offset)
        p=x@ridge+y.mean()
    else:
        medians=np.nan_to_num(np.nanmedian(a,axis=0))
        np.save(base/f"{key}_fill.npy",medians)
        a=impute(a,medians)
        tree=new_tree(a,y,names,ROUNDS)
        tree.save_model(str(base/f"{key}.txt"))
        pd.DataFrame(dict(feature=names,gain=tree.feature_importance("gain"))).to_csv(base/f"{key}_gain.csv",index=False)
        p=tree.predict(a,num_threads=4)
    return calibration(p)


def predict_arm(df,key,base,tag):
    use=thin(df,key)
    score=np.full(len(df),np.nan)
    aux={}
    if not use.any():
        return score,aux
    a=df.loc[use,COLUMNS[key]].to_numpy(dtype='float32')
    if key in TREE_KEYS or key=="Q":
        a=impute(a,np.load(base/f"{key}_fill.npy"))
    if key=="N":
        import deep
        score[use]=deep.predict(df,base,tag)
    elif key=="Q":
        heads=[]
        for side in (1,-1):
            for rem in range(1,QSTEPS+1):
                model=lgb.Booster(model_file=str(base/f"Q_{side}_{rem}.txt"))
                p=model.predict(a,num_threads=4)
                if rem<QSTEPS:
                    aux[f"q_{side}_{rem}"]=p
                else:
                    heads.append(p)
        score=np.where(heads[0]>=heads[1],np.maximum(heads[0],0.),-np.maximum(heads[1],0.))
    elif key=="R":
        ref=np.load(base/"R.npz")
        score[use]=transform(a,ref["stats"])@ref["coef"]+ref["offset"]
    else:
        model=lgb.Booster(model_file=str(base/f"{key}.txt"))
        assert model.feature_name()==COLUMNS[key]
        score[use]=model.predict(a,num_threads=4)
    return score,aux


def fixed(x):
    # Strict one-hour changes. Declining open interest cannot identify the reason for a close.
    a=(x.oi_1h>.05)&(x.rel12>.03)&(x.of15>.06)&(x.top_pos_1h>0)&(x.clv>=.7)
    b=(x.oi_1h<-.04)&(x.rel12>.04)&(x.of15>.06)&(x.rate<0)&(x.clv>=.7)
    c=(x.oi_1h<-.05)&(x.rel12<-.05)&(x.of60<-.02)&(x.of5>.02)&(x.body>0)
    lead=(x.x_z288.abs()>=2)&(x.x_basis.abs()>=.002)&(x.x_coverage==1)&(x.x_lead12*x.x_basis<0)&(x.x_z288*x.x_basis>0)
    return dict(A=np.where(a,x.oi_1h+x.rel12,0.),
                B=np.where(b,x.rel12-x.oi_1h,0.),
                C=np.where(c,-x.rel12-x.oi_1h,0.),
                L=np.where(lead,-np.sign(x.x_basis)*x.x_z288.abs(),0.))


def score_frame(x,tag,fold,keys,meta):
    result=x[["sym","t","px","depth","amount","vol288"]].copy().reset_index(drop=True)
    predetermined=fixed(x)
    for k in keys:
        if k in FIXED:
            p=predetermined[k]
            cut=0.
        else:
            p,aux=predict_arm(x,k,MODELS/fold,tag)
            for name,value in aux.items():
                result[name]=value
            cut=meta[k]["cut"]
        result[k]=p
        result[k+"_cut"]=cut
    return result


def fit_all(keys):
    # Train for both quarter starts, then for the fixed 2026 evaluation.
    full=train_frame()
    for fold,(begin,finish) in FOLDS.items():
        out=MODELS/fold
        out.mkdir(exist_ok=True)
        z,skips=fit_rows(full,fold)
        meta={}
        for key in keys:
            if key in FIXED:
                continue
            available=full.loc[full.t<begin-DAY,["sym","t"]+FULL] if key=="Q" else None
            cut=fit_arm(z,key,out,available)
            del available
            meta[key]=dict(n=int(fit_mask(z,key).sum()),cut=cut,max_label=str(history.date(z.t.max()+HOLD+3)),
                           skipped=skips,n_inputs=len(COLUMNS[key]))
            print(fold,key,meta[key],flush=True)
        if fold!="frozen":
            v=read("valid")
            v=v[(v.t>=begin)&(v.t<finish)].reset_index(drop=True)
            assert v.t.min()>=begin
            score_frame(v,"valid",fold,keys,meta).to_parquet(STORE/f"{fold}_{batch(keys)}.parquet",index=False)
            del v
        (out/f"{batch(keys)}.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        del z


def batch(keys):
    return "deep" if keys==["N"] else "main"


def cached(tag):
    if tag=="valid":
        frames=[]
        for fold in ["jul","oct"]:
            x=pd.read_parquet(STORE/f"{fold}_main.parquet")
            n=pd.read_parquet(STORE/f"{fold}_deep.parquet")
            assert (x.t.values==n.t.values).all() and (x.sym.values==n.sym.values).all()
            x["N"]=n.N
            x["N_cut"]=n.N_cut
            x["fold"]=fold
            frames.append(x)
        out=pd.concat(frames,ignore_index=True)
    else:
        assert tag in ("test","case")
        x=aligned(tag)
        meta={}
        for code in ["main","deep"]:
            meta.update(json.loads((MODELS/"frozen"/(code+".json")).read_text()))
        out=score_frame(x,tag,"frozen",list(NAMES),meta)
        out["fold"]="frozen"
    assert out.t.is_monotonic_increasing and (out.sym.eq(CASE)==(tag=="case")).all()
    return out
