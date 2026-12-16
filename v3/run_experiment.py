"""Run V3 offline. Locks separate development, chronological review and the target-only replay."""
import sys
from pathlib import Path
import itertools
import pandas as pd
import numpy as np
from common import *
from panels import COLUMNS,FOLDS,NAMES,aligned
from learners import fit_all,cached
from engine import run

DELTA_PAIRS=[("T","P"),("I","T"),("X","I"),("D1","D0"),("R","X"),("N","X"),("Q","X")]
DESIGN=ROOT/"method.sha256"
DEVELOP=ROOT/"development.sha256"
EVALUATION=ROOT/"evaluation.sha256"
MAIN=[k for k in NAMES if k!="N"]


def method():
    assert digest(ROOT/"protocol.md")== (ROOT/"protocol.sha256").read_text().strip().lower()
    for line in (V2/"design.sha256").read_text(encoding="utf-8").splitlines():
        h,name=line.split(" ",1)
        assert digest(V2/name)==h
    paths=[ROOT/p for p in ("protocol.md","amendments.md","common.py","cohort.py","cohort.parquet","flow.py",
                            "panels.py","learners.py","deep.py","engine.py","run_experiment.py")]
    paths+=[V2/p for p in ("data.py","features.py","ledger.py","market.py","inference.py")]
    paths+=[ROOT/p for p in ("interest/align.py","cross/align.py","depth/align.py")]
    paths.append(V2/"evaluation.sha256")
    for line in (V2/"evaluation.sha256").read_text(encoding="utf-8").splitlines():
        h,name=line.split(" ",1)
        if name.startswith("data/") and name.endswith(("quality.csv","events.parquet","case.parquet")):
            assert digest(V2/name)==h,name
            paths.append(V2/name)
    seal(DESIGN,paths)


def inputs(tags):
    paths=[]
    for tag in tags:
        for name in ("base.parquet","flow.parquet","seq.npy","interest.parquet","cross.parquet","depth.parquet"):
            paths.append(STORE/f"{tag}_{name}")
        if tag in ("init","train","valid"):
            paths.append(STORE/f"{tag}_labels.parquet")
    for tag in sorted(set(tags)-{"case"}):
        directory=V2/"data"/tag
        quality=pd.read_csv(directory/"quality.csv")
        assert not quality.sym.duplicated().any()
        for r in quality.itertuples():
            p=directory/(r.sym+".npy")
            assert digest(p)==r.sha256,p
            paths.append(p)
    paths.append(ROOT/"interest"/("extra4h.parquet" if "test" in tags else "extra4h_dev.parquet"))
    return paths


def lock_development():
    verify(DESIGN)
    seal(DEVELOP,[DESIGN,*inputs(["init","train","valid"])])


def eligibility():
    verify(DESIGN)
    verify(DEVELOP)
    scores=cached("valid")
    assert scores.t.min()>=WINS["valid"][0] and scores.t.max()<WINS["test"][0]
    assert CASE not in set(scores.sym)
    scores.to_parquet(OUT/"valid_scores.parquet",index=False)
    reports=[]
    for key in NAMES:
        rec,*_=run(key,scores,"valid",OUT)
        reports.append(rec)
        print(key,rec["n"],rec["ret"],rec["stress"],rec["pass_valid"],flush=True)
    tab=pd.DataFrame(reports)
    f=OUT/"validation.csv"
    if f.exists():
        pd.testing.assert_frame_equal(tab,pd.read_csv(f),check_dtype=False,check_exact=False,atol=1e-10)
    else:
        tab.to_csv(f,index=False)


def lock_review():
    verify(DESIGN)
    verify(DEVELOP)
    val=pd.read_csv(OUT/"validation.csv")
    assert list(val.key)==list(NAMES)
    model_files=sorted(p for p in MODELS.rglob("*") if p.is_file())
    assert len(model_files)>40
    seal(EVALUATION,[DESIGN,DEVELOP,OUT/"validation.csv",OUT/"valid_scores.parquet",
                     *model_files,*inputs(["test","case"])])
    print("Evaluation sealed",digest(EVALUATION),flush=True)


def deltas(d):
    rows=[]
    for n,(a,b) in enumerate(DELTA_PAIRS):
        y=d[a]-d[b]
        lo,hi=inference.circular_ci(y,seed=SEED+501+n)
        rows.append(dict(treatment=a,reference=b,delta=y.sum(),lo=lo,hi=hi,
                         p=inference.sign_p(inference.weeks(y),SEED+301+n)))
    tab=pd.DataFrame(rows)
    tab["holm"]=inference.holm(tab.p)
    tab["significant"]=tab.holm<=.05
    tab.to_csv(OUT/"incremental.csv",index=False)


def stages():
    verify(DESIGN)
    verify(DEVELOP)
    verify(EVALUATION)
    val=pd.read_csv(OUT/"validation.csv").set_index("key")
    scores=cached("test")
    assert scores.t.min()>=WINS["test"][0] and CASE not in set(scores.sym)
    scores.to_parquet(OUT/"test_scores.parquet",index=False)
    factors=market.build("test")
    factors.to_csv(OUT/"market.csv")
    rows=[]
    windows=[]
    curves={}
    trades={}
    for key in NAMES:
        row,z,c=run(key,scores,"test",OUT)
        windows.append(row.copy())
        curves[key]=ledger.daily(c)
        trades[key]=z
        reg=market.regress(curves[key],factors)
        reg["factor_n"]=reg.pop("n")
        row.update(reg)
        row.update(inference.evaluate(z,c))
        row["pass_valid"]=bool(val.loc[key,"pass_valid"])
        for window in ("early","qlib"):
            sub,*_=run(key,scores,window,OUT)
            windows.append(sub)
            row[window+"_return"]=sub["ret"]
            if window=="qlib":
                row["minute"]=sub["worst_min"]
                row["missing_minutes"]=sub["lost_mark"]
        rows.append(row)
        print("Replayed",key,flush=True)
    trial=pd.DataFrame(rows)
    trial["holm"]=inference.holm(trial.raw)
    overlap=[]
    for a,b in itertools.combinations(NAMES,2):
        overlap.append((a,b,inference.near_overlap(trades[a],trades[b])))
    pd.DataFrame(overlap,columns=["a","b","fraction"]).to_csv(OUT/"overlap.csv",index=False)
    fail={}
    keep=[]
    for r in trial.itertuples():
        reasons=inference.gate(r)
        if r.over_volume or r.stress_over:
            reasons.append("超过整根成交额")
        if not reasons:
            if any(inference.near_overlap(trades[k],trades[r.key])>.5 for k in keep):
                reasons.append("重复机会")
            else:
                keep.append(r.key)
        fail[r.key]=" / ".join(reasons)
    trial["failed"]=trial.key.map(fail)
    trial["passed"]=trial.key.isin(keep)
    trial.to_csv(OUT/"final.csv",index=False)
    pd.DataFrame(windows).to_csv(OUT/"windows.csv",index=False)
    (OUT/"accepted.json").write_text(json.dumps(keep),encoding="utf-8")
    deltas(curves)
    print(trial[["key","n","ret","stress","p_coin","holm","passed"]].to_string(index=False),flush=True)
    del scores
    case=cached("case")
    assert case.sym.eq(CASE).all()
    case.to_parquet(OUT/"case_scores.parquet",index=False)
    results=[]
    for key in NAMES:
        r,*_=run(key,case,"case",OUT)
        results.append(r)
    pd.DataFrame(results).to_csv(OUT/"case.csv",index=False)


def main(args):
    for action in args:
        print("Begin",action,flush=True)
        if action=="method":
            method()
        elif action=="dev":
            lock_development()
        elif action in ("train","neural"):
            verify(DESIGN)
            verify(DEVELOP)
            fit_all(MAIN if action=="train" else ["N"])
        elif action=="validate":
            eligibility()
        elif action=="freeze":
            lock_review()
        elif action=="review":
            stages()
        else:
            raise ValueError(action)


if __name__=="__main__":
    main(sys.argv[1:] or ["method","dev","train","neural","validate","freeze","review"])
