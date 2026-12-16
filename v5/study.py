"""All fixed account rules and all admissions are computed here. Alias keys never invoke V4 exit variants."""
from context import *
from fit_tree import LABELS,FOLDS,forecast
import book,experiment as exp,controls
import itertools

METHOD=HOME/"method.sha256"
PREDICT=HOME/"predictions.sha256"
DEVELOP=HOME/"validation.sha256"
FINAL=HOME/"evaluation.sha256"
PAIRS=[("Split","Direct"),("Temporal","Split"),("Early","Confirm")]

def method():
    assert digest(HOME/"protocol.md")== (HOME/"protocol.sha256").read_text().strip().lower()
    exp.check()
    files=[HOME/p for p in ("protocol.md","protocol.sha256","context.py","extend.py","scan.py","dataset.py","temporal.py",
                 "fit_tree.py","study.py","events.parquet","days.csv","features.parquet",
                 "dec/manifest.csv","audit_qlib.py","snapshot_check.csv")]
    files.extend(V4/f for f in ("method.sha256","evaluation.sha256","validation.sha256","history.sha256","recent.sha256",
             "history_models.sha256","recent_models.sha256","qa/funding_exceptions.csv","qa/funding_scan.json"))
    for src in ("history","recent"):
        files.extend(HOME/f"{src}_{suffix}" for suffix in ("x.parquet","dev.parquet","seq.npy"))
    for f in pd.read_csv(HOME/"dec"/"manifest.csv").itertuples():
        assert digest(HOME/f.file)==f.sha256
        files.append(HOME/f.file)
    lock(METHOD,files)


def predictions():
    check(METHOD)
    files=[METHOD]
    for name in FOLDS:
        cfg=json.loads((FIT/name/"design.json").read_text())
        assert cfg["last_label"]+DAY<=cfg["split"] and cfg["split"]+60*DAY==cfg["first"]
        assert set(cfg["thresholds"])==set(LABELS)
        files.extend(p for p in (FIT/name).iterdir() if p.is_file())
    lock(PREDICT,files)


def validate(dest=OUT):
    check(PREDICT)
    f=forecast("valid")
    rows=[]
    for key in LABELS:
        row,_,_=book.run(f,key,"valid",dest)
        rows.append(row)
        print("validation",key,row["pass_valid"],flush=True)
    pd.DataFrame(rows).to_csv(dest/"valid.csv",index=False)
    if dest==OUT:
        lock(DEVELOP,[PREDICT,dest/"valid.csv",*(dest/"valid").glob("*")])


def freeze():
    for p in (METHOD,PREDICT,DEVELOP):
        check(p)
    lock(FINAL,[METHOD,PREDICT,DEVELOP])


def contrast(days,pairs,tag,path):
    rec=[]
    for i,(better,baseline) in enumerate(pairs):
        z=days[better]-days[baseline]
        lo,hi=b.inference.circular_ci(z,seed=SEED+11+i)
        rec.append(dict(tag=tag,model=better,baseline=baseline,delta=z.sum(),lo=lo,hi=hi,
                    p=b.inference.sign_p(b.ledger.weeks(z),SEED+210+i)))
    frame=pd.DataFrame(rec)
    frame["holm"]=b.inference.holm(frame.p)
    frame.to_csv(path,index=False)
    return frame


def risk_stats(row,z,c,tag,fx,marks):
    daily=b.ledger.daily(c)
    row.update(exp.inference_row(z,c,WINS[tag][0]))
    row.update(controls.worst(z,marks))
    coef=b.market.regress(daily,fx)
    coef["factor_n"]=coef.pop("n")
    row.update(coef)
    row["drop5"]=(z.pnl.sum()-z.pnl.nlargest(5).sum())/b.ledger.CASH if len(z)>0 else 0.
    row["bottom5"]=(z.pnl.sum()-z.pnl.nsmallest(5).sum())/b.ledger.CASH if len(z)>0 else 0.
    return daily


def review(tag,dest=OUT):
    assert tag in ("external","test")
    for path in (METHOD,FINAL,PREDICT,DEVELOP):
        check(path)
    valid=pd.read_csv(OUT/"valid.csv").set_index("key")
    x=forecast(tag)
    marks=controls.suspected_windows()
    fx=b.market.build(tag)
    fx.to_csv(dest/(tag+"_factors.csv"))
    rows=[]
    subrows=[]
    logs={}
    days={}
    extra={}
    if tag=="test":
        for window in ("early","qlib"):
            extra[window]=forecast(window)
    for key in LABELS:
        row,z,c=book.run(x,key,tag,dest)
        days[key]=risk_stats(row,z,c,tag,fx,marks)
        row["pass_valid"]=bool(valid.loc[key,"pass_valid"])
        logs[key]=z
        for k,part in extra.items():
            u,_,_=book.run(part,key,k,dest)
            subrows.append(u)
            row[k+"_return"]=u["ret"]
            if k=="qlib":
                row.update(minute=u["worst_min"],missing_minutes=u["lost_mark"])
        rows.append(row)
        print(tag,key,row["n"],flush=True)
    checks=pd.DataFrame(rows)
    checks["holm"]=b.inference.holm(checks.raw)
    checks.to_csv(dest/(tag+".csv"),index=False)
    if subrows:
        pd.DataFrame(subrows).to_csv(dest/"windows.csv",index=False)
    pd.DataFrame([(x,y,exp.overlap(logs[x],logs[y])) for x,y in itertools.combinations(LABELS,2)],
                 columns=["a","b","overlap"]).to_csv(dest/(tag+"_overlap.csv"),index=False)
    contrast(days,PAIRS,tag,dest/(tag+"_pairs.csv"))


def decide(dest=OUT):
    rows=[]
    accepted=[]
    a=pd.read_csv(dest/"external.csv")
    z=pd.read_csv(dest/"test.csv")
    assert list(a.key)==list(z.key)==list(LABELS)
    overlap={}
    for tag in ("external","test"):
        for w in pd.read_csv(dest/(tag+"_overlap.csv")).itertuples():
            overlap[w.a,w.b]=max(w.overlap,overlap.get((w.a,w.b),0))
    split={"Early","Confirm","Split","Probe","Press"}
    for old,new in zip(a.itertuples(),z.itertuples()):
        failures1=exp.reasons(old)
        failures2=exp.reasons(new)
        key=new.key
        same=any((k in split and key in split) or overlap[k,key]>.50 for k in accepted)
        pass_account=not (same or failures1 or failures2)
        if pass_account:
            accepted.append(key)
        rows.append(dict(key=key,name=LABELS[key],valid=new.pass_valid,external=old.ret,test=new.ret,
                     external_p=old.holm,test_p=new.holm,failed_external=" / ".join(failures1),
                     failed_test=" / ".join(failures2),duplicate=same,historical_pass=pass_account))
    pd.DataFrame(rows).to_csv(dest/"final.csv",index=False)
    (dest/"historical.json").write_text(json.dumps(accepted),encoding="utf-8")
    # The underlying samples have already been examined by earlier studies.
    (dest/"accepted.json").write_text("[]",encoding="utf-8")
    print("Historical",accepted,"No new independent confirmation",flush=True)


def case(dest=OUT):
    assert (dest/"final.csv").exists()
    x=forecast("case")
    assert x.sym.eq(CASE).all()
    x.to_parquet(dest/"case_scores.parquet",index=False)
    rows=[book.run(x,k,"case",dest)[0] for k in LABELS]
    pd.DataFrame(rows).to_csv(dest/"case.csv",index=False)


if __name__=="__main__":
    for action in sys.argv[1:]:
        if action in ("external","test"):
            review(action)
        else:
            dict(method=method,predictions=predictions,validate=validate,freeze=freeze,decide=decide,case=case)[action]()
