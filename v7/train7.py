"""No evaluation-period returns, immutable calibration windows, separate long and short regressions."""
from rules7 import *
from proxy7 import attach,PRC
import lightgbm as lgb
MONEY=("L","S")
def locked_code():
    assert digest(ROOT/"protocol.md")== (ROOT/"protocol.sha256").read_text().strip()
    verify(ROOT/"clock/audit.sha256")
    ctx.check(PRIOR/"method.sha256")
    b.verify(V4/"method.sha256")
    inputs=[ROOT/s for s in ("protocol.md","protocol.sha256","base7.py","rules7.py","scan7.py","labels7.py","proxy7.py",
                         "train7.py","discovery7.py","diagnostics/discovery.csv","clock/causal.py","clock/audit.sha256")]
    inputs.extend(DATA/p for src in ("history","recent") for p in [src+"_events.parquet",*[f"{src}_dev{h}.parquet" for h in HOURS]])
    inputs.extend([V6/"release.sha256",PRIOR/"method.sha256",V4/"method.sha256",V4/"recent.sha256",V4/"history.sha256"])
    seal(FROZEN,inputs)

def data_lock(src):
    verify(FROZEN)
    q=DATA/f"{src}_premium.sha256"
    verify(q)
    seal(ROOT/f"{src}_inputs.sha256",[q,FROZEN,DATA/f"{src}_premium.parquet",DATA/f"{src}_schedule.parquet"])

def objective(y,side,label):
    # The auxiliary net hit flags in the label store are not training targets.
    debit=y[side+"_debit"].to_numpy()
    if label=="debit":
        return debit
    if label=="hit":
        return (debit>0.).astype(float)
    if label=="tail":
        return (debit>=.15).astype(float)
    raise KeyError(label)

def train(src,root=FIT):
    verify(FROZEN)
    verify(ROOT/f"{src}_inputs.sha256")
    x=attach(src)
    ys={h:pd.read_parquet(DATA/f"{src}_dev{h}.parquet") for h in HOURS}
    for h,y in ys.items():
        pd.testing.assert_frame_equal(x.iloc[:len(y)][SYMT],y[SYMT],check_exact=True)
        assert not y.sym.eq(CASE).any()
    cols=[k for k in x.columns if k not in {"sym","t","stage","px","last_rate","fee_age","time_to_funding"}]
    nc=len(cols)-len(PRC)
    assert cols[nc:]==PRC
    meta=META+["run","last","age","period","eta","pred","ready","premium","proxy"]+["stage_"+str(j) for j in range(6)]
    for fold,(source_,l,r,tag) in FOLDS.items():
        if src!=source_: continue
        folder=root/fold
        folder.mkdir(exist_ok=True,parents=True)
        left,right=tick(l),tick(r)
        split=left-60*DAY
        pred=np.flatnonzero(x.t.between(split,right-1))
        f=x.iloc[pred]
        p=f[meta].reset_index(drop=True)
        assert not f.sym.eq(CASE).any() or fold=="frozen"
        info=dict(fold=fold,tag=tag,src=src,first=left,last=right,split=split,features=cols,base_cols=nc,training={})
        future=f[cols].to_numpy(dtype=np.float32)
        for h in HOURS:
            y=ys[h]
            eligible=y.t+h*12+3+DAY<=split
            idx=np.flatnonzero(eligible&y.L_net.notna()&y.S_net.notna())
            known=y.iloc[idx]
            last=int(known.t.max())+h*12+3
            assert last+DAY<=split and not x.sym.iloc[idx].eq(CASE).any()
            a=x.iloc[idx][cols].to_numpy(dtype=np.float32)
            fill=fit_tree.training_fills(a)
            np.save(folder/f"fill{h}.npy",fill)
            tr=fit_tree.fill(a,fill)
            live=fit_tree.fill(future,fill)
            cfg=dict(rows=len(tr),censored=int(eligible.sum()-len(tr)),expiry=last)
            info["training"][h]=cfg
            def target(label,side,name,simple=False):
                z=objective(known,side,label)
                assert np.isfinite(z).all()
                n=nc if simple else len(cols)
                obj="regression" if label=="debit" else "binary"
                vals=np.minimum(z,1.)
                params=dict(objective=obj,num_leaves=10,min_data_in_leaf=150,learning_rate=.055,max_bin=63,lambda_l2=12.,
                            num_threads=5,force_col_wise=True,deterministic=True,seed=SEED,verbosity=-1)
                net=lgb.train(params,lgb.Dataset(tr[:,:n],label=vals,feature_name=cols[:n]),num_boost_round=72)
                net.save_model(str(folder/(name+".txt")))
                p[name]=net.predict(live[:,:n],num_threads=5)
                cfg[name]=float(vals.mean())
            for side in MONEY:
                target("debit",side,side+str(h))
                if h==24:
                    target("debit",side,side+"base",True)
                    target("hit",side,side+"hit")
                    target("tail",side,side+"tail")
                    p[side+"score"]=p[side+"24"]+.04*(p[side+"hit"]-.5)+.1*(p[side+"tail"]-cfg[side+"tail"])
        p["fold"]=fold
        thresholds=assign(p,left)
        cal=p.t<left
        p[cal].to_parquet(folder/"calibration.parquet",index=False)
        p[~cal].to_parquet(folder/"scores.parquet",index=False)
        info.update(thresholds=thresholds,cal=int(cal.sum()),events=int((~cal).sum()),case=int(p.sym.eq(CASE).sum()))
        (folder/"design.json").write_text(json.dumps(info,indent=2,allow_nan=False),encoding="utf8")
        print(fold,info["training"][24]["rows"],info["cal"],info["events"],flush=True)
    if root==FIT:
        seal(ROOT/f"{src}_predictions.sha256",[ROOT/f"{src}_inputs.sha256",
             *(k for f,spec in FOLDS.items() if spec[0]==src for k in files(root/f))])

if __name__=="__main__":
    for task in sys.argv[1:]:
        if task=="lock":
            locked_code()
        else:
            data_lock(task)
            train(task)
