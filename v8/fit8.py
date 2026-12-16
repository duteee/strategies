"""Conditional entry and settlement risk. No fitted branch ever reads the current fold's outcomes."""
from base8 import *
import xgboost as xgb
TARGETS=("span","wait","lead","stay")
def label(a,t):
    # All rows have the post-signal bar and t+74 complete in the potential training window.
    u=np.arange(len(t))
    ix=t[:,None]+2+np.arange(73)
    p=a[ix,VW].astype(float)
    close=a[ix,C].astype(float)
    known=np.isfinite(a[ix,RATE])
    marks=a[ix,MARK].astype(float)
    ok=((p>0)&np.isfinite(p)&(a[ix,Q]>0)&(close>0)&np.isfinite(close)&(~known|((marks>0)&np.isfinite(marks)))).all(axis=1)
    prior=np.isfinite(a[t[:,None]+2-np.arange(109),RATE])
    last=np.where(known,np.arange(73),-109)
    last[:,0]=np.where(prior.any(axis=1),-prior.argmax(axis=1),-109)
    ok&=(np.arange(1,73)-np.maximum.accumulate(last,axis=1)[:,:72]).max(axis=1)<=108
    flows=np.nan_to_num(a[ix,RATE].astype(float)*marks)
    results=[]
    for side in (-1,1):
        pay=np.cumsum(np.minimum(-side*flows,0.),axis=1)
        def trade(start,end):
            hit=side*(close[:,start:end]/p[:,start,None]-1.)<=-.15
            j=np.minimum(end,np.where(hit.any(axis=1),start+hit.argmax(axis=1)+2,end))
            return (side*(p[u,j]-p[:,start])-.001*(p[u,j]+p[:,start])+pay[u,j]-pay[:,start])/p[:,0]
        span=trade(0,5)
        wait=trade(5,72)
        lead=trade(0,72)-wait
        stay=((side-.001)*(p[:,5]-p[:,2])+pay[:,5]-pay[:,2])/p[:,2]
        results.extend([span,wait,lead,stay])
    y=np.column_stack(results)
    y[~ok]=np.nan
    assert not np.isinf(y).any()
    return y

def make(src,frame,cut):
    # At most the last training cutoff in this source, never valid/final horizon labels past it.
    prev=frame[frame.t+75+DAY<=cut]
    assert not prev.sym.eq(CASE).any()
    assert prev.index.equals(pd.RangeIndex(len(prev)))
    z=np.full((len(prev),8),np.nan)
    end=cut-DAY-START[src]
    for sym,ix in prev.groupby("sym",sort=False).indices.items():
        a=bars(src,sym)[:end]
        t=prev.t.to_numpy()[ix]-START[src]
        assert (t>=107).all() and (t+74<len(a)).all()
        with np.errstate(invalid="ignore",divide="ignore"):
            z[ix]=label(a,t)
    fields=[k+side for side in ("S","L") for k in TARGETS]
    return pd.concat([prev[SYMT],pd.DataFrame(z,columns=fields)],axis=1)
def setup(cols,y):
    return xgb.XGBRegressor(n_estimators=64,objective="reg:squarederror",max_depth=3,learning_rate=.06,
       reg_lambda=15,min_child_weight=100,tree_method="hist",max_bin=128,subsample=1.,
       colsample_bytree=1.,random_state=197104,n_jobs=4,verbosity=0).fit(cols,y)
def assign8(df,first,side):
    suffix="S" if side<0 else "L"
    cal=df.t<first
    assert cal.sum()>=25
    out={}
    for key,score in [("Span",df["span"+suffix]),("Switch",df["wait"+suffix]+df["lead"+suffix].clip(lower=0))]:
        cut=max(.002,float(score[cal].quantile(.90)))
        selection=np.where(score>cut,side*score,0.)
        df[key+suffix]=selection
        out[key+suffix]=cut
    df["defer"+suffix]=df["lead"+suffix]<0
    df["exit"+suffix]=(df.pred*side>=.0005)&(df["stay"+suffix]<-.001)
    return out

def train(src,output):
    folds={k:r for k,r in FOLDS.items() if r[0]==src}
    last=max(tick(r[1])-60*DAY for r in folds.values())
    a=attach(src)
    x=a[a.stage_4.eq(1)&a.sym.ne(CASE)].reset_index(drop=True)
    del a
    assert x.t.is_monotonic_increasing and x.eta.eq(6).all() and np.isfinite(x.pred).all()
    y=make(src,x,last)
    y.to_parquet(output/(src+"_targets.parquet"),index=False)
    for key,(_,l,r,tag) in folds.items():
        folder=output/key
        folder.mkdir(exist_ok=True)
        left,right=tick(l),tick(r)
        split=left-60*DAY
        ok=y.t+75+DAY<=split
        idx=np.flatnonzero(ok&y.spanS.notna())
        past=y.iloc[idx]
        pd.testing.assert_frame_equal(past[SYMT],x.iloc[idx][SYMT])
        assert past.t.max()+75+DAY<=split and past.notna().all().all()
        tr=x.iloc[idx]
        design=tr[FEATURES].astype("float32")
        future=x[x.t.between(split,right-1)].reset_index(drop=True)
        live=future[FEATURES].astype("float32")
        p=future[["sym","t","pred","eta"]].copy()
        info=dict(first=left,end=right,split=split,expiry=int(past.t.max())+75,rows=len(past),
                   censored=int(ok.sum()-len(idx)),cal=int((p.t<left).sum()),version=xgb.__version__,thresholds={})
        for suffix,sign in [("S",-1),("L",1)]:
            for k in TARGETS:
                name=k+suffix
                offset=0. if k=="wait" else np.maximum(sign*tr.pred.values,0.)
                held=0. if k=="wait" else np.maximum(sign*future.pred.values,0.)
                label128=np.minimum(past[name].values,1.)+offset
                model=setup(design,label128)
                model.save_model(folder/(name+".ubj"))
                p[name]=model.predict(live).astype(float)-held
                assert np.isfinite(p[name]).all()
            info["thresholds"].update(assign8(p,left,sign))
        p["fold"]=key
        p[p.t<left].to_parquet(folder/"calibration.parquet",index=False)
        p[p.t>=left].to_parquet(folder/"prediction.parquet",index=False)
        info["events"]=int((p.t>=left).sum())
        (folder/"summary.json").write_text(json.dumps(info,indent=2,allow_nan=False),encoding="utf8")
        print(key,info["rows"],info["events"],info["thresholds"],flush=True)
if __name__=="__main__":
    if sys.argv[1:]==["lock"]:
        fixed()
    elif sys.argv[1:]==["fit"]:
        require(SPEC)
        for src in ("history","recent"): train(src,MODEL)
        pack(PRED,[SPEC,*files(MODEL)])
    else: raise SystemExit("lock or fit")
