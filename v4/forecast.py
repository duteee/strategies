"""Offline, target-free ledger for frozen-model research scores. No accounts or order output."""
import argparse
from datetime import date as calendar_date
from base import *
import learn
from targets import load_events

R=OUT/"diagnostics"/"race"
F=MODELS/"frozen"
READINESS=tick("2027-01-01")
STOP=tick("2028-01-01")


def contract():
    verify(ROOT/"method.sha256")
    verify(ROOT/"recent_models.sha256")
    verify(R/"locked.sha256")
    return json.loads((F/"design.json").read_text(encoding="utf-8"))


def validate(x,design,left,right):
    cols=design["cols"]
    want=set(cols)|{"t","sym","stage","px"}
    if len(x.columns)!=len(want) or set(x)!=want:
        raise ValueError("Expected the 83 pre-trade columns only, with no outcomes")
    if not pd.api.types.is_integer_dtype(x.t) or not pd.api.types.is_integer_dtype(x.stage):
        raise ValueError("Tick and stage must be integers")
    if not x.t.between(left,right-1).all() or not x.t.is_monotonic_increasing:
        raise ValueError("Input events must be ordered and within the declared interval")
    symbols=x.sym.dropna().unique()
    if x.sym.isna().any() or set(symbols)&(EXCLUDE|{"BTCUSDT","ETHUSDT",CASE}):
        raise ValueError("Excluded instrument")
    if any(not isinstance(s,str) or not s.endswith("USDT") or s!=s.upper() for s in symbols):
        raise ValueError("Invalid contract name")
    if x.duplicated(["sym","t"]).any() or not x.stage.isin(range(4)).all():
        raise ValueError("Duplicate key or invalid stage")
    if x[["sym","t","stage","px","amount","vol288","depth"]].isna().any().any():
        raise ValueError("Incomplete timing, size or price")
    if np.isinf(x[cols+["px"]].to_numpy(float)).any() or not (x.px>0).all():
        raise ValueError("Invalid price or feature")
    for i in range(4):
        if not x[f"stage_{i}"].eq(x.stage.eq(i)).all():
            raise ValueError("Inconsistent stage indicators")


def score(x,design):
    if not len(x):
        schema=learn.META+"u10 u20 u50 d10 d20 q05 q50 q95 long_ev short_ev tail asym joint".split()
        return pd.DataFrame(columns=schema+list(learn.NAMES)+["fold"]+"neither up_first down_first survive loss M N".split())
    a=learn.impute(x[design["cols"]].to_numpy(dtype="float32"),np.load(F/"fill.npy"))
    p={}
    for k in ("u10","u20","u50","d10","d20","q05","q50","q95"):
        p[k]=learn.lgb.Booster(model_file=str(F/(k+".txt"))).predict(a,num_threads=4)
    for k in ("long_ev","short_ev"):
        reg=learn.xgb.XGBRegressor(n_jobs=4)
        reg.load_model(F/(k+".ubj"))
        p[k]=reg.predict(a)
    out=learn.scores(x,learn.ordered(pd.DataFrame(p))[0])
    for k,th in design["cut"].items():
        out[k]=np.where(out[k].gt(th),out[k]*(-1 if k=="H" else 1),0.)
    out["K"]=out.G
    out["L"]=out.G
    out["fold"]="frozen"
    m=learn.xgb.XGBClassifier(n_jobs=4)
    m.load_model(R/"frozen"/"barrier.ubj")
    out[["neither","up_first","down_first"]]=m.predict_proba(a)
    for key in ("survive","loss"):
        out[key]=learn.lgb.Booster(model_file=str(R/"frozen"/(key+".txt"))).predict(a,num_threads=4)
    edges=pd.read_csv(R/"fit.csv",dtype=str).set_index("fold").loc["frozen"].astype(float)
    pool=out.stage.lt(3)
    edge=.2*out.up_first-.15*out.down_first
    rel=out.survive/np.maximum(1.e-9,out.survive+out.loss)
    out["M"]=np.where(pool&(edge>edges.mcut),edge,0.)
    out["N"]=np.where(pool&out.survive.ge(edges.min_survival)&(rel>edges.ncut),rel,0.)
    return out


def historical():
    design=contract()
    x=load_events("recent")
    x=x[x.t.between(design["first"],design["last"]-1)].reset_index(drop=True)
    validate(x,design,*WINS["test"])
    got=score(x,design)
    assert len(got)==64192
    a=learn.read_scores("test")
    b=pd.read_parquet(R/"frozen"/"scores.parquet")
    b=b.loc[~b.case].drop(columns="case").reset_index(drop=True)
    for z in (a,b):
        pd.testing.assert_frame_equal(got[z.columns],z,check_exact=True)
    mini=x.iloc[:500].copy()
    pd.testing.assert_frame_equal(score(mini,design),got.iloc[:len(mini)],check_exact=True)
    bad=[mini,mini.assign(ret=0.),mini.assign(sym=CASE),pd.concat([mini.iloc[:1],mini])]
    for i,wrong in enumerate(bad):
        try:
            validate(wrong,design,*((READINESS,READINESS+DAY) if i==0 else WINS["test"]))
        except ValueError:
            continue
        raise AssertionError("Unblocked invalid test "+str(i))
    print("Historical only. Exact rows",len(got),"instruments",got.sym.nunique(),
          "frozen signals",len(learn.NAMES)+2,"prefix and 4 invalid inputs checked")


def record(utc,path):
    design=contract()
    if calendar_date.fromisoformat(utc).isoformat()!=utc:
        raise ValueError("Expected ISO UTC date")
    left=tick(utc)
    if not READINESS<=left<STOP:
        raise ValueError("Reserved offline research window is 2027 UTC only")
    path=Path(path).resolve(strict=True)
    h=digest(path)
    x=pd.read_parquet(path).reset_index(drop=True)
    if digest(path)!=h:
        raise ValueError("Input changed")
    validate(x,design,left,left+DAY)
    result=score(x,design)
    assert len(result)==len(x)
    folder=ROOT/"forward"/utc
    folder.mkdir(exist_ok=False,parents=True)
    target=folder/"all_scores.parquet"
    result.to_parquet(target,index=False)
    previous=folder.parent/str((pd.Timestamp(utc)-pd.Timedelta(days=1)).date())/"record.json"
    meta=dict(utc=utc,events=len(result),instruments=int(x.sym.nunique()),input_sha256=h,
              scores_sha256=digest(target),method=digest(ROOT/"method.sha256"),script=digest(Path(__file__)),
              primary=digest(ROOT/"recent_models.sha256"),extra=digest(R/"locked.sha256"),
              previous=digest(previous) if previous.exists() else None,
              status="observation_only",clock="open of UTC 5m bar",eligibility=False)
    with (folder/"record.json").open("x",encoding="utf-8") as file:
        json.dump(meta,file,indent=2)
    print("Observations",len(result),"recorded in",folder)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--replay",action="store_true")
    group.add_argument("--day",nargs=2,metavar=("YYYY-MM-DD","EVENTS_PARQUET"))
    options=parser.parse_args()
    historical() if options.replay else record(*options.day)
