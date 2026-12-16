"""Expanding windows, held-back score thresholds and fitted finite-horizon stopping."""
from base import *
from targets import GUARD,DECISIONS,HOLD,COST,load_events,responses
from stages import META
import lightgbm as lgb
import xgboost as xgb

FOLDS={
    "jul25":("recent","2025-07-01","2025-10-01","valid"),
    "oct25":("recent","2025-10-01","2026-01-01","valid"),
    "frozen":("recent","2026-01-01","2026-12-14","test"),
    "jan22":("history","2022-01-01","2022-07-01","external"),
    "jul22":("history","2022-07-01","2023-01-01","external"),
    "jan23":("history","2023-01-01","2023-07-01","external"),
    "jul23":("history","2023-07-01","2024-01-01","external"),
    "jan24":("history","2024-01-01","2024-07-01","external")}
NAMES={"A":"收缩后突破","B":"主动买入加速","C":"回踩收复","D":"冲高破位空",
       "E":"持续上涨分类","F":"右尾分位差","G":"多阈值右尾","H":"负期望空",
       "I":"首次突破联合","J":"再加速与收复","K":"右尾跟踪退出","L":"右尾拟合 Q"}
QCOLS="progress low high setback hour short realized recent logq surge signed carry side".split()
PCTS={"E":.9,"F":.9,"G":.9,"H":.9,"I":.85,"J":.9}
ALGO=dict(num_leaves=10,min_data_in_leaf=150,learning_rate=.055,lambda_l2=12.,
          max_bin=63,num_threads=4,seed=SEED,deterministic=True,force_col_wise=True,verbosity=-1)


def make(x,y,cols,task="regression",rounds=64,**extra):
    opts=dict(ALGO,objective=task,**extra)
    return lgb.train(opts,lgb.Dataset(x,label=y,feature_name=cols),num_boost_round=rounds)


def impute(x,median):
    return np.where(np.isfinite(x),x,median).astype("float32")


def train_exit(folder,details):
    nxt=None
    for h in reversed(DECISIONS):
        features,ok,inc,ratio=details[h]
        assert len(features)==len(ok) and ok.sum()>100
        target=inc[ok].copy()
        if nxt is not None:
            # Transition exists only if the adverse barrier had not already triggered.
            target+=ratio[ok]*np.maximum(nxt[ok],0.)
        assert np.isfinite(target).all()
        x=features[ok]
        med=np.nan_to_num(np.nanmedian(x,axis=0))
        np.save(folder/f"exit_{h}_fill.npy",med)
        model=make(impute(x,med),np.clip(target,-.25,.4),QCOLS,rounds=48)
        model.save_model(str(folder/f"exit_{h}.txt"))
        nxt=np.zeros(len(ok))
        nxt[ok]=model.predict(impute(x,med),num_threads=4)


def scores(f,p):
    # The discrete tail estimate assigns fixed payoff increments at each threshold.
    p["tail"]=.10*p.u10+.16*p.u20+.34*p.u50-.10*p.d10-.14*p.d20
    p["asym"]=p.q95+p.q05+2*p.q50
    p["joint"]=.50*p.long_ev+.30*p["tail"]+.20*(p["asym"]/3)
    s=f[META].copy()
    for col in p:
        s[col]=p[col].values
    first=f.stage==0
    accel=f.stage==1
    reclaim=f.stage==2
    failure=f.stage==3
    s["A"]=np.where(first&(f["squeeze"]<1.)&(f.prior_range<.22),f.ex6.clip(lower=.0001),0)
    s["B"]=np.where(accel&(f.buy6>.08)&(f.clv48>.8),f.buy6,0.)
    s["C"]=np.where(reclaim&(f.flow_shift>0)&(f.buy3>0),f.r3,0.)
    s["D"]=np.where(failure&(f.buy6<-.06),f.buy6,0.)
    s["E"]=np.where(first|accel,p.u20,np.nan)
    s["F"]=np.where(~failure,p["asym"],np.nan)
    s["G"]=np.where(~failure,p["tail"],np.nan)
    s["H"]=np.where(~first,p.short_ev,np.nan)
    s["I"]=np.where(first,p.joint,np.nan)
    s["J"]=np.where(accel|reclaim,p.joint,np.nan)
    return s


def apply_thresholds(s,cal):
    cut={}
    for k,v in PCTS.items():
        eligible=cal[k].dropna().values
        assert len(eligible)>=25,k
        th=max(0.,float(np.quantile(eligible,v)))
        cut[k]=th
        s[k]=np.where(s[k].gt(th),s[k]*(-1 if k=="H" else 1),0.)
    s["K"]=s.G
    s["L"]=s.G
    return cut


def fit_fold(fold,x):
    src,b,e,tag=FOLDS[fold]
    first=tick(b)
    last=tick(e)
    split=first-60*DAY
    folder=MODELS/fold
    folder.mkdir(exist_ok=True,parents=True)
    assert x.t.is_monotonic_increasing and not x.sym.eq(CASE).any()
    z=x.loc[x.t+HOLD+3<=split-DAY].reset_index(drop=True)
    assert len(z)>1000 and z.t.max()+HOLD+3<=split-DAY
    y,steps=responses(z,src,split-DAY,True)
    cached=pd.read_parquet(STORE/f"{src}_development.parquet").iloc[:len(y)]
    assert np.array_equal(cached.t,z.t) and np.array_equal(cached.sym,z.sym)
    pd.testing.assert_frame_equal(y,cached[y.columns],check_exact=True)
    train_exit(folder,steps)
    del steps
    ok=y.notna().all(axis=1)
    nskip=int((~ok).sum())
    y=y.loc[ok]
    cols=[k for k in z if k not in ("sym","stage","t","px")]
    a=z.loc[ok,cols].to_numpy("float32")
    med=np.nan_to_num(np.nanmedian(a,axis=0))
    np.save(folder/"fill.npy",med)
    train=impute(a,med)
    future=x.loc[(x.t>=split)&(x.t<last)].reset_index(drop=True)
    assert not future.sym.eq(CASE).any()
    predict=impute(future[cols].to_numpy("float32"),med)
    p={}
    for name,level in [("u10",.1),("u20",.2),("u50",.5),("d10",-.1),("d20",-.2)]:
        target=(y.ret>=level if level>0 else y.ret<=level).astype(int)
        model=make(train,target,cols,"binary")
        model.save_model(str(folder/f"{name}.txt"))
        p[name]=model.predict(predict,num_threads=4)
    for name,q in [("q05",.05),("q50",.50),("q95",.95)]:
        model=make(train,y.ret,cols,"quantile",rounds=84,alpha=q)
        model.save_model(str(folder/f"{name}.txt"))
        p[name]=model.predict(predict,num_threads=4)
    for name,col in [("long_ev","netlong"),("short_ev","netshort")]:
        model=xgb.XGBRegressor(objective="reg:squarederror",n_estimators=72,max_depth=3,
                  learning_rate=.055,min_child_weight=180,reg_lambda=20.,tree_method="hist",
                  max_bin=64,subsample=1.,colsample_bytree=1.,n_jobs=4,random_state=SEED)
        model.fit(train,y[col].clip(-.35,.65).to_numpy())
        model.save_model(folder/f"{name}.ubj")
        p[name]=model.predict(predict)
    p=pd.DataFrame(p)
    p,violations=ordered(p)
    r=scores(future,p)
    cal=r.loc[r.t<first]
    r=r.loc[r.t>=first].copy()
    cut=apply_thresholds(r,cal)
    r["fold"]=fold
    r.to_parquet(STORE/f"{fold}_scores.parquet",index=False)
    audit=dict(fold=fold,source=src,n=len(y),unknown=nskip,cols=cols,cal=len(cal),score=len(r),
               cut=cut,first=first,last=last,split=split,last_label=int(z.t.max()+HOLD+3),
               violations=violations)
    (folder/"design.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(fold,"fit",len(y),"calibration",len(cal),"scores",len(r),flush=True)


def ordered(p):
    # Sort crossed quantiles and enforce nested upper/lower probability events separately.
    count={}
    for cols,asc in [(["u10","u20","u50"],False),(["d10","d20"],False),(["q05","q50","q95"],True)]:
        r=p[cols].values
        v=np.sort(r,axis=1)
        if not asc:
            v=v[:,::-1]
        count[cols[0]]=int((v!=r).any(axis=1).sum())
        p[cols]=v
    return p,count


def case_scores():
    d=MODELS/"frozen"
    metadata=json.loads((d/"design.json").read_text())
    x=load_events("recent",case=True)
    assert (x.t>=WINS["case"][0]).all()
    a=impute(x[metadata["cols"]].to_numpy(dtype="float32"),np.load(d/"fill.npy"))
    p={}
    for k in ("u10","u20","u50","d10","d20","q05","q50","q95"):
        p[k]=lgb.Booster(model_file=str(d/f"{k}.txt")).predict(a,num_threads=4)
    for name in ("long_ev","short_ev"):
        model=xgb.XGBRegressor(n_jobs=4)
        model.load_model(d/f"{name}.ubj")
        p[name]=model.predict(a)
    out=scores(x,ordered(pd.DataFrame(p))[0])
    for k,th in metadata["cut"].items():
        out[k]=np.where(out[k].gt(th),out[k]*(-1 if k=="H" else 1),0.)
    out["K"]=out.G
    out["L"]=out.G
    out["fold"]="frozen"
    return out


def read_scores(tag):
    if tag=="case":
        return case_scores()
    original="test" if tag in ("early","qlib") else tag
    f=pd.concat([pd.read_parquet(STORE/f"{k}_scores.parquet") for k,spec in FOLDS.items() if spec[-1]==original],
                ignore_index=True)
    l,r=WINS[tag]
    f=f[(f.t>=l)&(f.t<r)].reset_index(drop=True)
    assert f.t.is_monotonic_increasing and not f.sym.eq(CASE).any()
    return f


def fit(source):
    x=load_events(source)
    for fold,spec in FOLDS.items():
        if spec[0]==source:
            fit_fold(fold,x)
