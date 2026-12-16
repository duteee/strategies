"""The reservation, execution, stress, anti-trend and statistical code paths are the frozen ones."""
from base8 import *
from concurrent.futures import ProcessPoolExecutor
def conditional_entries(k,z,shock=False):
    wait=np.zeros(len(z),int)
    if k.startswith("Late"): wait[:]=5
    if k.startswith("Switch"): wait[z.defer.to_numpy(bool)]=5
    if not k.startswith("Exit"): assert z.eta.eq(6).all()
    return z.t.to_numpy()+2+int(shock)+wait,wait

def plan8(x,k,tag):
    q,audit=ledger7_plan(x,k,tag)
    if len(q) and k.startswith("Switch"):
        signal=x.loc[x[k].ne(0)].set_index(SYMT)
        q["defer"]=signal.loc[pd.MultiIndex.from_frame(q[SYMT]),"defer"+k[-1]].to_numpy(bool)
    else: q["defer"]=False
    return q,audit
ledger7_plan=ledger7.plan
def exit_book(g):
    notices={}
    for side,sign in (("L",1),("S",-1)):
        for sym,z in g.loc[g["exit"+side]].groupby("sym",sort=False):
            v=z.t.to_numpy()
            assert (np.diff(v)>0).all() and (z.pred*sign>=.0005).all()
            notices[sym,sign]=v
    return notices

@lru_cache(maxsize=4)
def inputs(tag):
    ref="test" if tag in ("early","qlib") else tag
    a=scores(tag)
    p=pd.concat([pd.read_parquet(MODEL/key/"prediction.parquet") for key,f in FOLDS.items() if f[3]==ref],ignore_index=True)
    p=p[p.t.between(WINS[tag][0],WINS[tag][1]-1)].reset_index(drop=True)
    assert not p.sym.eq(CASE).any() and not p.duplicated(SYMT).any()
    pre=a[a.stage_4.eq(1)].reset_index(drop=True)
    pd.testing.assert_frame_equal(pre[SYMT+["fold","eta","pred"]],p[SYMT+["fold","eta","pred"]],check_exact=True)
    for side in ("S","L"):
        for k in ("Span","Switch","defer"):
            pre[k+side]=p[k+side]
        for k in ("Now","Late"):
            pre[k+side]=p["Switch"+side]
        a["Exit"+side]=a[BASE[side]]
    return a,pre,exit_book(p)
def replay(k,tag,dest):
    all_,pre,book=inputs(tag)
    x=all_ if k.startswith("Exit") else pre
    with ExitStack() as s:
        for key,item in [("horizon",hours8),("entries",conditional_entries),("notices",lambda _:book),
                         ("GATED",{"ExitS","ExitL"}),("plan",plan8)]:
            s.enter_context(patch.object(ledger7,key,item))
        return ledger7.run(x,k,tag,dest)
@lru_cache(maxsize=2)
def controls8(tag):
    fx=pd.read_csv(PRIOR/"output"/f"{tag}_factors.csv",index_col=0,parse_dates=True)
    assert fx.index[0]==date(WINS[tag][0])
    return fx,controls.suspected_windows()
def work(job):
    k,tag,dest=job
    row,z,c=replay(k,tag,dest)
    assert not z.sym.eq(CASE).any()
    extra=[]
    if tag in ("external","test"):
        study.risk_stats(row,z,c,tag,*controls8(tag))
    if tag=="test":
        for sub in ("early","qlib"):
            data,_,_=replay(k,sub,dest)
            row[sub+"_return"]=data["ret"]
            if sub=="qlib": row.update(minute=data["worst_min"],missing_minutes=data["lost_mark"])
            extra.append(data)
    print(tag,k,row["n"],flush=True)
    return row,extra

def matched(tag,dest):
    def order(folder,k):
        return pd.read_parquet(folder/tag/f"{k}_orders.parquet",columns=["sym","t","qty","side"])
    for a,c in COMPARE:
        folder=OUT if a.startswith("Exit") else dest
        pd.testing.assert_frame_equal(order(dest,a),order(folder,c),check_exact=True)
    for side in ("L","S"):
        for k,h in (("Now",2),("Late",7),("Span",2)):
            z=pd.read_parquet(dest/tag/f"{k+side}_trades.parquet")
            assert (z.enter==z.t+h).all()

def summary(tag,df,dest):
    df["pass_valid"]=pd.read_csv(dest/"valid.csv").pass_valid
    df["holm"]=b.inference.holm(df.raw)
    previous=[pd.read_csv(r/"output"/(tag+".csv")).raw.to_numpy() for r in (PRIOR,V6,V7)]
    allp=np.concatenate([*previous,df.raw.to_numpy()])
    assert len(allp)==50
    df["pool50"]=b.inference.holm(allp)[-len(KEYS):]
    days={k:pd.read_csv(dest/tag/f"{k}_daily.csv").net.values for k in KEYS}
    for k in BASE.values(): days[k]=pd.read_csv(OUT/tag/f"{k}_daily.csv").net.values
    study.contrast(days,COMPARE,tag,dest/(tag+"_pairs.csv"))
    tr={k:pd.read_parquet(dest/tag/f"{k}_trades.parquet") for k in KEYS}
    pd.DataFrame([(a,c,experiment.overlap(tr[a],tr[c])) for a,c in itertools.combinations(KEYS,2)],
                 columns=["a","b","overlap"]).to_csv(dest/f"{tag}_overlap.csv",index=False)
def run(tag,dest=RESULT):
    rows=[];sub=[]
    with ProcessPoolExecutor(2) as pool:
        for r,x in pool.map(work,[(k,tag,dest) for k in KEYS]):
            rows.append(r)
            sub+=x
    df=pd.DataFrame(rows)
    assert list(df.key)==KEYS
    matched(tag,dest)
    if tag!="valid": summary(tag,df,dest)
    df.to_csv(dest/f"{tag}.csv",index=False)
    if sub: pd.DataFrame(sub).to_csv(dest/"windows.csv",index=False)
    if tag=="valid" and dest==RESULT: pack(LOCK,[SPEC,PRED,dest/"valid.csv",*files(dest/"valid")])
    print(df[["key","ret","stress","pass_valid"]].to_string(index=False),flush=True)

def decide(dest=RESULT):
    tags=["external","test"]
    tests={n:pd.read_csv(dest/(n+".csv")).set_index("key",drop=False) for n in tags}
    pairs={n:pd.read_csv(dest/(n+"_pairs.csv")) for n in tags}
    ov={}
    for n in tags:
        for r in pd.read_csv(dest/(n+"_overlap.csv")).itertuples():
            ov[r.a,r.b]=max(r.overlap,ov.get((r.a,r.b),0.))
    rows=[];approved=[]
    for k in KEYS:
        passed=True
        d={"key":k,"control":k.startswith(("Now","Late")),"valid":bool(tests["test"].loc[k,"pass_valid"])}
        for n in tags:
            r=tests[n].loc[k]
            bad=experiment.reasons(r)
            if not r.pool50<=.05: bad.append("Holm50")
            if k.startswith(("Exit","Switch")):
                subset=pairs[n].query("model==@k")
                assert len(subset)==(2 if k.startswith("Switch") else 1)
                if not ((subset.delta>0)&(subset.holm<=.05)).all(): bad.append("择时增量")
            d[n]=r.ret
            d[n+"_p"]=r.pool50
            d["failed_"+n]=" / ".join(bad)
            passed=passed and not bad
        dup=any(k[:-1]==a[:-1] or ov[a,k]>.50 for a in approved)
        passed=bool(passed and not dup and not d["control"] and d["valid"])
        if passed: approved.append(k)
        rows.append(dict(**d,duplicate=dup,historical_pass=passed))
    pd.DataFrame(rows).to_csv(dest/"final.csv",index=False,encoding="utf8")
    (dest/"historical.json").write_text(json.dumps(approved))
    (dest/"accepted.json").write_text("[]")
    print("Historical",approved,"Independent forward sample absent.",flush=True)

if __name__=="__main__":
    for action in sys.argv[1:]:
        require(SPEC,PRED)
        if action=="valid": run(action)
        elif action=="freeze":
            require(LOCK)
            pack(DONE,[SPEC,PRED,LOCK])
        elif action in ("external","test","decide"):
            require(LOCK,DONE)
            if action=="decide": decide()
            else: run(action)
        else: raise ValueError(action)
