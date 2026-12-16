"""Isolated accounts with real short-side paths, joint slot competition and fixed tests."""
from shared6 import *
from train6 import train,scores

def cross_check(z,tag):
    # Identical entry plan plus an independently recomputed opposite exit.
    orig=pd.read_parquet(PRIOR/"output"/tag/"Direct_trades.parquet")
    pd.testing.assert_frame_equal(orig[SYMT+["qty","enter"]],z[SYMT+["qty","enter"]],check_exact=True)
    np.testing.assert_allclose(z.pnl,orig.opposite,rtol=1.e-10,atol=1.e-10)
    np.testing.assert_allclose(z.opposite,orig.pnl,rtol=1.e-10,atol=1.e-10)
    np.testing.assert_array_equal(z.leave,orig.reverse_exit)
    assert z.side.eq(-1).all()

def run_tag(tag,place=STORE):
    x=scores(tag)
    assert not x.sym.eq(CASE).any()
    if tag!="valid":
        fx=pd.read_csv(PRIOR/"output"/f"{tag}_factors.csv",index_col=0,parse_dates=True)
        assert fx.index[0]==date(WINS[tag][0])
        marks=controls.suspected_windows()
        ok=pd.read_csv(place/"valid.csv").set_index("key").pass_valid
    windows={k:scores(k) for k in ("early","qlib")} if tag=="test" else {}
    logs,days,rows,sub={}, {}, [], []
    for k in LABELS:
        row,z,c=book.run(x,k,tag,place)
        if k=="Mirror":
            cross_check(z,tag)
        row["shorts"]=len(z)-row["longs"]
        logs[k]=z
        if tag!="valid":
            days[k]=study.risk_stats(row,z,c,tag,fx,marks)
            row["pass_valid"]=bool(ok[k])
            for name,window in windows.items():
                r,_,_=book.run(window,k,name,place)
                row[name+"_return"]=r["ret"]
                sub.append(r)
                if name=="qlib":
                    row.update(minute=r["worst_min"],missing_minutes=r["lost_mark"])
        rows.append(row)
        print(tag,k,row["n"],flush=True)
    table=pd.DataFrame(rows)
    if tag!="valid":
        table["holm"]=b.inference.holm(table.raw)
        base=pd.read_csv(PRIOR/"output"/(tag+".csv"))
        table["pool22"]=b.inference.holm(np.r_[table.raw,base.raw])[:len(table)]
        overlap=[(a,c,experiment.overlap(logs[a],logs[c])) for a,c in itertools.combinations(LABELS,2)]
        pd.DataFrame(overlap,columns=["a","b","overlap"]).to_csv(place/(tag+"_overlap.csv"),index=False)
        for k in ("Split","Temporal"):
            old=pd.read_csv(PRIOR/"output"/tag/(k+"_daily.csv"))
            np.testing.assert_array_equal(old.date,pd.read_csv(place/tag/"Switch_daily.csv").date)
            days[k]=old.net.to_numpy()
        study.contrast(days,PAIRS,tag,place/(tag+"_pairs.csv"))
    table.to_csv(place/(tag+".csv"),index=False)
    if sub:
        pd.DataFrame(sub).to_csv(place/"windows.csv",index=False)

def decide(place=STORE):
    early,late=[pd.read_csv(place/(k+".csv")) for k in ("external","test")]
    assert list(early.key)==list(late.key)==list(LABELS)
    pairs={}
    for name in ("test","external"):
        for z in pd.read_csv(place/(name+"_overlap.csv")).itertuples():
            pairs[z.a,z.b]=max(z.overlap,pairs.get((z.a,z.b),0.))
    families=[{"Switch","Neural"},{"Fade","Break","Guard"},{"PathLong","PathShort","PathBoth"}]
    accepted=[]
    rows=[]
    for a,c in zip(early.itertuples(),late.itertuples()):
        k=a.key
        f=experiment.reasons(a)
        g=experiment.reasons(c)
        same=any(pairs[j,k]>.50 or any({j,k}<=grp for grp in families) for j in accepted)
        good=not(f or g or same or k=="Mirror")
        if good:
            accepted.append(k)
        rows.append(dict(key=k,name=LABELS[k],valid=c.pass_valid,external=a.ret,test=c.ret,
             external_p=a.holm,test_p=c.holm,failed_external=" / ".join(f),failed_test=" / ".join(g),
             duplicate=same,control=k=="Mirror",historical_pass=good))
    pd.DataFrame(rows).to_csv(place/"final.csv",index=False)
    (place/"historical.json").write_text(json.dumps(accepted),encoding="utf8")
    (place/"accepted.json").write_text("[]",encoding="utf8")
    print("Historical",accepted,"Independent confirmation absent",flush=True)

def case(place=STORE):
    assert (place/"final.csv").exists()
    x=scores("case")
    assert x.sym.eq(CASE).all()
    x.to_parquet(place/"case_scores.parquet",index=False)
    rows=[book.run(x,k,"case",place)[0] for k in LABELS]
    pd.DataFrame(rows).to_csv(place/"case.csv",index=False)

def main():
    for task in sys.argv[1:]:
        if task=="method":
            freeze()
        elif task=="fit":
            train()
        elif task=="validate":
            verify(METHOD)
            verify(PREDICT)
            run_tag("valid")
            lock(VALID,[PREDICT,STORE/"valid.csv",*files(STORE/"valid")])
        elif task=="freeze":
            for p in (METHOD,PREDICT,VALID):
                verify(p)
            lock(AUDIT,[METHOD,PREDICT,VALID])
        elif task in ("test","external","decide","case"):
            for p in (METHOD,PREDICT,VALID,AUDIT):
                verify(p)
            if task in ("test","external"):
                run_tag(task)
            else:
                {"case":case,"decide":decide}[task]()
        else:
            raise ValueError(task)
if __name__=="__main__":
    main()
