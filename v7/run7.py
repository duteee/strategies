"""Validate, lock, review, decide, then replay the excluded case. The candidate set is immutable."""
from rules7 import *
import ledger7
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

def links():
    return [FROZEN,*[ROOT/f"{s}_{k}.sha256" for s in ("history","recent") for k in ("inputs","predictions")]]

def lock_method():
    for h in links(): verify(h)
    verify(ROOT/"clock/audit.sha256")
    paths=[*links(),*(ROOT/k for k in ("run7.py","ledger7.py","amendments.md")),V6/"release.sha256",
           V4/"method.sha256",V4/"qa/funding_exceptions.csv",PRIOR/"study.py"]
    for tag in ("external","test"):
        paths.extend([PRIOR/"output"/(tag+"_factors.csv"),PRIOR/"output"/(tag+".csv"),V6/"output"/(tag+".csv")])
    seal(SETUP,paths)

@lru_cache(maxsize=1)
def per_tag(tag):
    main=scores(tag)
    if tag not in ("external","test"):
        return main,{},None,None
    extras={}
    if tag=="test":
        extras={k:scores(k) for k in ("early","qlib")}
    fac=pd.read_csv(PRIOR/"output"/f"{tag}_factors.csv",index_col=0,parse_dates=True)
    assert fac.index[0]==date(WINS[tag][0])
    return main,extras,fac,controls.suspected_windows()

def run_one(args):
    k,tag,dest=args
    data,extras,fac,marks=per_tag(tag)
    row,z,c=ledger7.run(data,k,tag,dest)
    add=[]
    if tag in ("external","test"):
        study.risk_stats(row,z,c,tag,fac,marks)
        for w,part in extras.items():
            sub,_,_=ledger7.run(part,k,w,dest)
            row[w+"_return"]=sub["ret"]
            if w=="qlib":
                row.update(minute=sub["worst_min"],missing_minutes=sub["lost_mark"])
            add.append(sub)
    print(tag,k,row["n"],flush=True)
    return row,add

def compare(tag,dest,df):
    def path(k): return dest/tag/(k+"_trades.parquet")
    tr={k:pd.read_parquet(path(k)) for k in LABELS}
    ov=[(a,c,experiment.overlap(tr[a],tr[c])) for a,c in itertools.combinations(LABELS,2)]
    pd.DataFrame(ov,columns=["a","b","overlap"]).to_csv(dest/(tag+"_overlap.csv"),index=False)
    days={k:pd.read_csv(dest/tag/(k+"_daily.csv")).net.values for k in LABELS}
    study.contrast(days,PAIR,tag,dest/(tag+"_pairs.csv"))
    v=pd.read_csv(dest/"valid.csv")
    assert list(v.key)==list(df.key)==list(LABELS)
    df["pass_valid"]=v.pass_valid
    df["holm"]=b.inference.holm(df.raw)
    p=[pd.read_csv(r/"output"/(tag+".csv")).raw for r in (PRIOR,V6)]
    df["pool40"]=b.inference.holm(np.r_[df.raw,p[0],p[1]])[:len(df)]
    for keys in (("CrossS","WaitS","CrossL","WaitL"),("Start","StartClock"),("Hot","HotClock"),("Fade","FadeClock")):
        q=[pd.read_parquet(dest/tag/(k+"_orders.parquet"),columns=SYMT+["qty"]) for k in keys]
        for z in q[1:]:
            pd.testing.assert_frame_equal(z,q[0],check_exact=True)

def accounts(tag,dest=OUT,workers=3):
    if tag=="case":
        assert (dest/"final.csv").is_file()
        scores(tag).to_parquet(dest/"case_scores.parquet",index=False)
    rows,small=[],[]
    tasks=[(k,tag,dest) for k in LABELS]
    from contextlib import nullcontext
    with (ProcessPoolExecutor(workers) if workers>1 else nullcontext()) as pool:
        for row,extra in (pool.map(run_one,tasks) if pool else map(run_one,tasks)):
            rows.append(row)
            small.extend(extra)
    df=pd.DataFrame(rows)
    assert list(df.key)==list(LABELS)
    if tag in ("external","test"):
        compare(tag,dest,df)
    if small:
        pd.DataFrame(small).to_csv(dest/"windows.csv",index=False)
    df.to_csv(dest/f"{tag}.csv",index=False)
    if tag=="valid" and dest==OUT:
        seal(VALID,[SETUP,dest/"valid.csv",*files(dest/"valid")])

def duplicate(prev,k,ov):
    return any(ov.get((a,k),0.)>.50 or any({a,k}<=grp for grp in GROUP) or
               (k=="Both" and a in ("Start","StartClock","Fade","FadeClock","FadeBase")) for a in prev)

def decide(dest=OUT):
    rows=[]
    approved=[]
    e,t=[pd.read_csv(dest/(u+".csv")) for u in ("external","test")]
    assert list(e.key)==list(t.key)==list(LABELS)
    overlap={}
    for tag in ("external","test"):
        for r in pd.read_csv(dest/(tag+"_overlap.csv")).itertuples():
            overlap[r.a,r.b]=max(r.overlap,overlap.get((r.a,r.b),0.))
    for a,c in zip(e.itertuples(),t.itertuples()):
        f=experiment.reasons(a)
        g=experiment.reasons(c)
        k=a.key
        dup=duplicate(approved,k,overlap)
        passed=not (f or g or dup)
        if passed: approved.append(k)
        rows.append(dict(key=k,name=LABELS[k],valid=c.pass_valid,external=a.ret,test=c.ret,
                    external_p=a.holm,test_p=c.holm,failed_external=" / ".join(f),failed_test=" / ".join(g),
                    duplicate=dup,historical_pass=passed))
    pd.DataFrame(rows).to_csv(dest/"final.csv",index=False)
    (dest/"historical.json").write_text(json.dumps(approved),encoding="utf8")
    (dest/"accepted.json").write_text("[]",encoding="utf8")
    print("Historical",approved,"Prospective period absent",flush=True)

def main():
    for action in sys.argv[1:]:
        if action=="method":
            lock_method()
        elif action=="valid":
            verify(SETUP)
            for h in links(): verify(h)
            accounts(action)
        elif action=="freeze":
            for h in [SETUP,VALID,*links()]: verify(h)
            seal(TESTED,[SETUP,VALID,*links()])
        elif action in ("external","test","decide","case"):
            for h in [SETUP,VALID,TESTED,*links()]: verify(h)
            if action=="decide": decide()
            else: accounts(action,workers=1 if action=="case" else 3)
        else:
            raise ValueError(action)
if __name__=="__main__":
    main()
