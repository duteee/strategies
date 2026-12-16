"""Offline, score-only evaluation with the 2026 frozen trees and cutoffs. Never sends or constructs orders."""
from rules7 import *
from proxy7 import attach
from datetime import date as daytype,datetime,timezone
import argparse
import lightgbm as lgb

def contract():
    for p in (FROZEN,SETUP,TESTED,ROOT/"recent_inputs.sha256",ROOT/"recent_predictions.sha256"):
        verify(p)
    return json.loads((FIT/"frozen"/"design.json").read_text())

def validate(x,design,left,right):
    required=set(design["features"])|{"sym","t","stage","px"}
    if set(x)!=required or x.columns.duplicated().any():
        raise ValueError("Only the frozen predictors, symbol, tick, stage and price are accepted.")
    if len(x)==0:
        return
    if not pd.api.types.is_integer_dtype(x.t) or x.t.isna().any() or not x.t.between(left,right-1).all():
        raise ValueError("Signal bars outside research window")
    if not x.t.is_monotonic_increasing or x.duplicated(SYMT).any():
        raise ValueError("Unordered or repeated signal")
    if x.sym.isna().any() or set(x.sym)&(EXCLUDE|{"ETHUSDT","BTCUSDT",CASE}):
        raise ValueError("Invalid instrument or case asset")
    if not all(isinstance(s,str) and s.endswith("USDT") and s==s.upper() for s in x.sym.unique()):
        raise ValueError("Unknown contract format")
    if not np.isfinite(x[META[3:]]).all().all() or not x.px.gt(0).all():
        raise ValueError("Missing trading inputs")
    if np.isinf(x[design["features"]].to_numpy(dtype=np.float32)).any():
        raise ValueError("Non-finite values")
    flags=x[["stage_"+str(j) for j in range(6)]].to_numpy()
    if not np.isin(flags,[0,1]).all() or not (flags.sum(axis=1)>=1).all() or not (flags.argmax(axis=1)==x.stage).all():
        raise ValueError("Stage mismatch")
    if not x.age.between(1,108).all() or not np.isfinite(x["last"]).all():
        raise ValueError("No recent funding observation")
    k=x.stable.eq(1)
    if not (x.eta.notna()==k).all() or not (x.period.notna()==k).all() or not (x.pred.notna()==k).all():
        raise ValueError("Invalid schedule")
    if not (x.loc[k,"eta"]+x.loc[k,"age"]).eq(x.loc[k,"period"]).all():
        raise ValueError("Invalid settlement time")

def infer(x,design):
    keys=design["features"]
    z=x[keys].to_numpy(dtype=np.float32)
    n=design["base_cols"]
    out=x[SYMT].copy()
    if not len(x):
        return out.reindex(columns=SYMT+list(LABELS))
    for h in HOURS:
        imputed=fit_tree.fill(z,np.load(FIT/"frozen"/f"fill{h}.npy",allow_pickle=False))
        for d in ("L","S"):
            for target in ([str(h),"base","hit","tail"] if h==24 else [str(h)]):
                name=d+target
                m=lgb.Booster(model_file=str(FIT/"frozen"/(name+".txt")))
                inp=imputed[:,:n] if target=="base" else imputed
                out[name]=m.predict(inp,num_threads=4)
                if not np.isfinite(out[name]).all():
                    raise ValueError(name)
            if h==24:
                freq=design["training"]["24"][d+"tail"]
                out[d+"score"]=out[d+"24"]+.04*(out[d+"hit"]-.5)+.1*(out[d+"tail"]-freq)
    masks=[x["stage_"+str(i)].eq(1) for i in range(6)]
    up,high,turn,cool,pre,post=masks
    big=x.run.ge(.5)
    ok=x["last"].ge(-.0005)
    def gate(k,flag,d,s):
        out[k]=np.where(flag&s.gt(design["thresholds"][k]["cut"]),d*s,0.)
    out["Hot"]=np.where(big&ok&up,-x.run,0.)
    out["HotClock"]=out.Hot
    gate("Stall",high,-1,out.S6)
    gate("Roll",turn,-1,out.Sscore)
    pool=high|turn|cool|(big&up)
    gate("FadeBase",pool,-1,out.Sbase)
    gate("Fade",pool,-1,out.S24)
    out["FadeClock"]=out.Fade
    out["Drift"]=np.where(pre&big&ok,-x.run,0.)
    out["CrossS"]=np.where(pre&x.pred.le(-.0005),x.pred,0.)
    out["WaitS"]=out.CrossS
    gate("After",post,-1,out.S6)
    gate("Start",up,1,out.Lscore)
    out["StartClock"]=out.Start
    out["Squeeze"]=np.where((up|high)&x["last"].le(-.001),-x["last"],0.)
    out["Recover"]=np.where(cool&ok&x.run.ge(.35),x.run,0.)
    out["CrossL"]=-out.CrossS
    out["WaitL"]=out.CrossL
    out["Both"]=np.where(out.Start.gt(-out.Fade),out.Start,np.where(out.Start.lt(-out.Fade),out.Fade,0.))
    return out

def archive(utc,path):
    design=contract()
    if daytype.fromisoformat(utc).isoformat()!=utc:
        raise ValueError("Use YYYY-MM-DD UTC")
    start=tick(utc)
    if start<END["recent"] or daytype.fromisoformat(utc)>=datetime.now(timezone.utc).date():
        raise ValueError("Only closed UTC days after this study are valid.")
    path=Path(path).resolve(strict=True)
    h=digest(path)
    x=pd.read_parquet(path).reset_index(drop=True)
    if digest(path)!=h:
        raise ValueError("Input was modified during loading")
    validate(x,design,start,start+DAY)
    result=infer(x,design)
    dest=ROOT/"observations"/utc
    dest.mkdir(parents=True,exist_ok=False)
    result.to_parquet(dest/"signals.parquet",index=False)
    info=dict(day=utc,rows=len(result),method=digest(SETUP),scorer=digest(Path(__file__)),
        inputs=h,signals=digest(dest/"signals.parquet"),created=datetime.now(timezone.utc).isoformat(),
        prospective_status="unverified",eligible=False)
    with (dest/"record.json").open("x",encoding="utf8") as file:
        json.dump(info,file,indent=2)
    print(dest)

def replay():
    design=contract()
    x=attach("recent")
    use=design["features"]+["sym","t","stage","px"]
    z=x.loc[x.t.between(design["first"],design["last"]-1)&x.sym.ne(CASE),use].reset_index(drop=True)
    validate(z,design,*WINS["test"])
    f=infer(z,design)
    test=scores("test")
    pd.testing.assert_frame_equal(f,test[f.columns],check_exact=True)
    small=z.iloc[:311].copy()
    pd.testing.assert_frame_equal(infer(small,design),f.iloc[:len(small)],check_exact=True)
    bad=[small.assign(returns=0.),small.assign(sym=CASE),small.assign(t=0),small.assign(age=0),
         pd.concat([small.iloc[:1],small],ignore_index=True)]
    for w in bad:
        try:
            validate(w,design,*WINS["test"])
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    info=dict(events=len(f),instruments=int(z.sym.nunique()),signals=len(LABELS)*len(f),days=int((z.t//DAY).nunique()),
              selected=int(f[list(LABELS)].ne(0).to_numpy().sum()),negative_tests=len(bad),prefix=len(small),input_cols=len(z.columns))
    print(info)
    (DIAG/"reload.json").write_text(json.dumps(info,indent=2),encoding="utf8")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    option=parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--replay",action="store_true")
    option.add_argument("--day",nargs=2,metavar=("UTC_DAY","FEATURES"))
    opt=parser.parse_args()
    if opt.replay: replay()
    else: archive(*opt.day)
