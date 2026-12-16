"""Fit only on established development labels and save unfiltered predictions before accounting."""
from shared6 import *
import lightgbm as lgb
from concurrent.futures import ThreadPoolExecutor

def join_events(src):
    old=pd.read_parquet(V4/"data"/f"{src}_events.parquet")
    new=pd.read_parquet(PRIOR/"features.parquet")
    new=new[new.t.between(START[src],END[src]-1)]
    old=old[old.stage.eq(3)].copy()
    old["stage"]=np.int8(5)
    both=pd.concat([new,old],ignore_index=True).sort_values(["t","sym","stage"])
    x=both.drop_duplicates(SYMT).reset_index(drop=True)
    assert len(x[x.stage.lt(5)])==len(new)
    assert not x.duplicated(SYMT).any() and x.t.is_monotonic_increasing
    for i in range(6):
        x["stage_"+str(i)]=x.stage.eq(i).astype("float32")
    assert not set(x.sym)&(b.EXCLUDE|{"BTCUSDT","ETHUSDT"})
    assert x.loc[x.sym.eq(CASE),"t"].ge(WINS["case"][0]).all()
    assert np.isfinite(x[book.META[3:]]).all().all()
    return x,len(old)-int(x.stage.eq(5).sum())

def directed(a,t):
    # Development only. Recompute each protective path separately, including settlement at exit.
    i=t+2
    n=len(i)
    u=np.arange(n)
    ids=i[:,None]+np.arange(DAY+1)
    price=a[i,VW].astype(float)
    paths=a[ids[:,:-1],C].astype(float)/price[:,None]-1
    funding=np.nan_to_num(a[ids,RATE].astype(float)*a[ids,MARK].astype(float))
    funding[:,0]=0.
    def leg(side):
        hit=side*paths<=-targets.GUARD
        h=np.minimum(DAY,np.where(hit.any(axis=1),hit.argmax(axis=1)+2,DAY))
        end=a[i+h,VW].astype(float)
        cost=targets.COST*(price+end)
        amount=side*(end-price)-cost
        pay=-side*funding
        net=(amount+np.cumsum(pay,axis=1)[u,h])/price
        nocredit=(amount+np.cumsum(np.minimum(0.,pay),axis=1)[u,h])/price
        return net,nocredit,hit.any(axis=1)
    l,ln,_=leg(1)
    s,sn,r=leg(-1)
    return np.column_stack([l,s,ln,sn,r])

def labels(x,src):
    limit=WINS["test"][0] if src=="recent" else tick("2024-01-01")
    z=x.loc[x.t+DAY+3<=limit,SYMT+["stage"]].reset_index(drop=True)
    assert not z.sym.eq(CASE).any()
    cols=SYMT+["netlong","netshort"]
    start=pd.read_parquet(PRIOR/f"{src}_dev.parquet",columns=cols)
    fail=pd.read_parquet(V4/"data"/f"{src}_development.parquet",columns=cols)
    # Both versions use the same price path. Prefer V5 at duplicate timestamps.
    lab=pd.concat([start,fail]).drop_duplicates(SYMT)
    y=z.merge(lab,on=SYMT,validate="one_to_one",how="left",indicator=True)
    assert y._merge.eq("both").all()
    valid=np.isfinite(y.netlong)&np.isfinite(y.netshort)
    out=np.full((len(y),5),np.nan)
    def work(arg):
        sym,idx=arg
        a=bars(src,sym)
        idx=idx[valid.values[idx]]
        for j in range(0,len(idx),512):
            k=idx[j:j+512]
            ti=y.t.values[k]-START[src]
            assert (ti+3+DAY<=limit-START[src]).all()
            out[k]=directed(a,ti)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(work,y.groupby("sym",sort=False,observed=True).indices.items()))
    np.testing.assert_allclose(out[valid,:2],y.loc[valid,["netlong","netshort"]],atol=1.e-10,rtol=1.e-10)
    assert np.isfinite(out[valid]).all() and (out[valid,2:4]<=out[valid,:2]+1.e-10).all()
    y[["long","short","risk"]]=out[:,2:]
    return y.drop(columns="_merge")

def estimate(folder,x,y,future,cols):
    a=x[cols].to_numpy(dtype=np.float32)
    fill=fit_tree.training_fills(a)
    train=fit_tree.fill(a,fill)
    data=fit_tree.fill(future[cols].to_numpy(dtype=np.float32),fill)
    np.save(folder/"fill.npy",fill)
    rec={}
    for target in ("long","short","risk"):
        stop=target=="risk"
        vals=np.minimum(y[target].to_numpy(dtype=float),1.)
        assert np.isfinite(vals).all()
        model=lgb.train({"objective":"binary" if stop else "regression","learning_rate":.055,
           "num_leaves":10,"min_data_in_leaf":150,"lambda_l2":12.,"max_bin":63,"num_threads":4,
           "force_col_wise":True,"deterministic":True,"seed":SEED,"verbosity":-1},
           lgb.Dataset(train,label=vals,feature_name=cols),num_boost_round=72)
        model.save_model(str(folder/(target+".txt")))
        rec[target]=model.predict(data,num_threads=4)
        assert np.isfinite(rec[target]).all()
    return pd.DataFrame(rec)

def apply(p,left):
    cal=(p.t<left)&p.sym.ne(CASE)
    five=p.stage.lt(5)
    assert p.loc[cal].shape[0]>0 and not p.loc[p.t<left,"sym"].eq(CASE).any()
    params={}
    def gate(name,score,mask):
        pool=np.abs(score[cal&mask])
        assert len(pool)>25 and np.isfinite(pool).all()
        cut=float(np.quantile(pool,.90))
        params[name]={"cut":cut,"pool":len(pool)}
        return mask&(score.abs()>cut)
    # Inputs from the archived first stage exist only for launch-like events.
    p["Mirror"]=-p.Direct.fillna(0.)
    for name,amp,direction in [("Down","v","d"),("Switch","v","d"),("Neural","nv","nd")]:
        v,d=p[amp],p[direction]
        floor=float(v[cal&five].median())
        raw= -v*(1.-d) if name=="Down" else v*(2*d-1.)
        keep=gate(name,raw,five&v.ge(floor))
        p[name]=np.where(keep,raw,0.)
        params[name]["floor"]=floor
    mask=p.risk.le(float(p.risk[cal].median()))
    for key,scope in [("Fade",p.stage.isin([1,2])),("Break",~five),("Guard",mask)]:
        # Negative predicted profit is never eligible. Quantiles use all observations in scope.
        base=p.short[cal&scope]
        assert len(base)>25
        cut=max(0.,float(base.quantile(.9)))
        params[key]={"cut":cut,"pool":len(base)}
        p[key]=np.where(scope&p.short.gt(cut),-p.short,0.)
    params["Guard"]["risk_max"]=float(p.risk[cal].median())
    best=p.short.where(~five,np.maximum(p.short,p.long))
    ties=five&p.short.eq(p.long)
    cut=max(0.,float(best[cal].quantile(.9)))
    signed=np.where(five&p.long.gt(p.short),best,-best)
    p["PathBoth"]=np.where(best.gt(cut)&~ties,signed,0.)
    p["PathLong"]=p.PathBoth.clip(lower=0.)
    p["PathShort"]=p.PathBoth.clip(upper=0.)
    params["PathBoth"]={"cut":cut,"pool":int(cal.sum())}
    assert np.isfinite(p[list(LABELS)]).all().all()
    return params

def train(root=MODEL):
    verify(METHOD)
    folds=[]
    for src in ("history","recent"):
        x,dups=join_events(src)
        cols=fit_tree.input_columns(x)
        assert len(cols)==81
        y=labels(x,src)
        pd.testing.assert_frame_equal(x.iloc[:len(y)][SYMT+["stage"]],y[SYMT+["stage"]],check_exact=True)
        root.mkdir(exist_ok=True,parents=True)
        x[SYMT+["stage"]].to_parquet(root/(src+"_events.parquet"),index=False)
        y.to_parquet(root/(src+"_dev.parquet"),index=False)
        print(src,len(x),dups,len(y),flush=True)
        for fold,(s,begin,end,tag) in FOLDS.items():
            if src!=s:
                continue
            folder=root/fold
            folder.mkdir(exist_ok=True)
            left,right=tick(begin),tick(end)
            split=left-60*DAY
            mature=(y.t+2*DAY+3<=split)
            trainid=np.flatnonzero(mature&y.long.notna()&y.short.notna())
            xx=x.iloc[trainid]
            yy=y.iloc[trainid]
            assert yy.t.max()+DAY+3<=split-DAY and not xx.sym.eq(CASE).any()
            cur=x[x.t.between(split,right-1)].reset_index(drop=True)
            pred=estimate(folder,xx,yy,cur,cols)
            p=pd.concat([cur[book.META],pred],axis=1)
            srcdir=PRIOR/"fit"/fold
            archive=pd.concat([pd.read_parquet(srcdir/(k+".parquet")) for k in ("calibration","prediction")],ignore_index=True)
            pd.testing.assert_frame_equal(cur[cur.stage<5][book.META].reset_index(drop=True),archive[book.META],check_dtype=False,check_exact=True)
            p=p.merge(archive[SYMT+["v","d","nv","nd","Direct"]],on=SYMT,how="left",validate="one_to_one")
            assert (p.Direct.isna()==p.stage.eq(5)).all()
            p["fold"]=fold
            cuts=apply(p,left)
            cal=p[p.t<left]
            future=p[p.t>=left]
            assert not cal.sym.eq(CASE).any() and future.t.is_monotonic_increasing
            cal.to_parquet(folder/"calibration.parquet",index=False)
            future.to_parquet(folder/"scores.parquet",index=False)
            info=dict(fold=fold,tag=tag,first=left,right=right,split=split,training=len(yy),
                      latest=int(yy.t.max()+DAY+3),censored=int(mature.sum()-len(yy)),cal=len(cal),
                      events=len(future),breaks=int(future.stage.eq(5).sum()),case=int(future.sym.eq(CASE).sum()))
            folds.append(info)
            (folder/"design.json").write_text(json.dumps(dict(**info,columns=cols,cuts=cuts),indent=2,allow_nan=False),encoding="utf8")
            print(fold,len(trainid),len(cal),len(future),flush=True)
    pd.DataFrame(folds).to_csv(root/"folds.csv",index=False)
    if root==MODEL:
        lock(PREDICT,[METHOD,*files(root)])

def scores(tag,root=MODEL):
    left,right=WINS[tag]
    ref="test" if tag in ("early","qlib","case") else tag
    m=pd.concat([pd.read_parquet(root/fold/"scores.parquet") for fold,spec in FOLDS.items() if spec[3]==ref],ignore_index=True)
    out=m[m.sym.eq(CASE).eq(tag=="case")&m.t.between(left,right-1)].reset_index(drop=True)
    assert out.t.is_monotonic_increasing and not out.duplicated(SYMT).any()
    return out

if __name__=="__main__":
    train()
