"""V4 staged experiment, including an earlier, independently fitted historical challenge."""
import itertools
from base import *
from targets import YCOLS
import learn,book
from learn import NAMES,FOLDS
from book import CASH
METHOD=ROOT/"method.sha256"
VALID=ROOT/"validation.sha256"
FINAL=ROOT/"evaluation.sha256"


def lock_method():
    assert digest(ROOT/"protocol.md")== (ROOT/"protocol.sha256").read_text().strip().lower()
    for row in (V2/"design.sha256").read_text(encoding="utf-8").splitlines():
        h,k=row.split(" ",1)
        assert digest(V2/k)==h,k
    paths=[ROOT/p for p in ("protocol.md","protocol.sha256","base.py","assemble.py","stages.py",
                            "targets.py","learn.py","book.py","experiment.py","controls.py")]
    paths.extend(V2/k for k in ("data.py","ext/exclusions.py","ledger.py","market.py","inference.py"))
    seal(METHOD,paths)


def source_lock(src):
    return ROOT/(src+".sha256")


def predicted_lock(src):
    return ROOT/(src+"_models.sha256")


def lock_input(src):
    verify(METHOD)
    paths=[METHOD,STORE/f"{src}_development.parquet",STORE/f"{src}_events.parquet",DIR[src]/"quality.csv"]
    if src=="recent":
        paths+=[ROOT/"dec/manifest.csv",V2/"evaluation.sha256",V3/"snapshot_check.csv"]
    else:
        paths.extend(ROOT/"history"/k for k in ["manifest.csv","api_manifest.csv"])
        paths.extend(sorted(DIR[src].glob("*.py")))
    for r in pd.read_csv(DIR[src]/"quality.csv").itertuples():
        file=DIR[src]/(r.sym+".npy")
        assert digest(file)==r.sha256,r.sym
        paths.append(file)
    seal(source_lock(src),paths)


def train(src):
    verify(METHOD)
    verify(source_lock(src))
    learn.fit(src)
    paths=[source_lock(src)]
    for key,spec in FOLDS.items():
        if spec[0]==src:
            paths.extend(sorted(p for p in (MODELS/key).glob("*") if p.is_file()))
            paths.append(STORE/f"{key}_scores.parquet")
    seal(predicted_lock(src),paths)


def validation():
    verify(METHOD)
    verify(source_lock("recent"))
    verify(predicted_lock("recent"))
    x=learn.read_scores("valid")
    rows=[]
    for name in NAMES:
        row,*_=book.run(x,name,"valid",OUT)
        rows.append(row)
        print("Validation",name,row["n"],row["pass_valid"],flush=True)
    f=OUT/"validation.csv"
    table=pd.DataFrame(rows)
    if f.exists():
        pd.testing.assert_frame_equal(table,pd.read_csv(f),check_dtype=False,check_exact=False,atol=1e-10)
    else:
        table.to_csv(f,index=False)
    if OUT==ROOT/"output":
        seal(VALID,[predicted_lock("recent"),f,*sorted((OUT/"valid").glob("*"))])


def freeze():
    locks=[METHOD,VALID,source_lock("recent"),source_lock("history"),predicted_lock("recent"),predicted_lock("history")]
    for f in locks:
        verify(f)
    val=pd.read_csv(OUT/"validation.csv")
    assert list(val.key)==list(NAMES)
    seal(FINAL,[*locks,ROOT/"qa/funding_exceptions.csv",ROOT/"qa/funding_scan.json"])


def inference_row(z,c,left):
    if not len(z):
        return dict(**{k:1. for k in inference.PRIMARY},p14=1.,raw=1.,lo=0.,hi=0.)
    d=ledger.daily(c)
    half=(z.pnl-z.opposite)/(2*CASH)
    week=half.groupby((z.enter-left)//(7*DAY)).sum().values
    v=[half.to_numpy(),week,ledger.weeks(d),ledger.weeks(ledger.daily(c,"btc_net")),
       z.groupby("sym").pnl.sum().to_numpy()/CASH]
    p={k:inference.sign_p(values,SEED+i) for i,(k,values) in enumerate(zip(inference.PRIMARY,v))}
    lo,hi=inference.circular_ci(d)
    return dict(**p,p14=inference.sign_p(ledger.weeks(d,14),SEED+13),raw=max(p.values()),lo=lo,hi=hi)


def pairs(trials,tag):
    rows=[]
    for j,k in enumerate(["K","L"]):
        y=trials[k]-trials["G"]
        lo,hi=inference.circular_ci(y,seed=SEED+10+j)
        rows.append(dict(key=k,reference="G",tag=tag,delta=y.sum(),lo=lo,hi=hi,
                         p=inference.sign_p(ledger.weeks(y),SEED+30+j)))
    f=pd.DataFrame(rows)
    f["holm"]=inference.holm(f.p)
    f.to_csv(OUT/(tag+"_exits.csv"),index=False)


def overlap(a,b):
    if not len(a) or not len(b):
        return 0.
    if len(a)>len(b):
        a,b=b,a
    ref={(s,side):np.sort(g.enter.values) for (s,side),g in b.groupby(["sym","side"])}
    n=0
    for u,g in a.groupby(["sym","side"]):
        if u not in ref:
            continue
        times=ref[u]
        ix=g.enter.values
        n+=int((times.searchsorted(ix-DAY)<times.searchsorted(ix+DAY,side="right")).sum())
    return n/len(a)


def check():
    verify(METHOD)
    verify(FINAL)
    verify(VALID)
    for src in ("recent","history"):
        verify(source_lock(src))
        verify(predicted_lock(src))


def review(tag):
    from controls import suspected_windows,worst
    assert tag in ("test","external")
    x=learn.read_scores(tag)
    l,r=WINS[tag]
    assert x.t.ge(l).all() and x.t.lt(r).all()
    v=pd.read_csv(OUT/"validation.csv").set_index("key")
    fx=market.build(tag)
    fx.to_csv(OUT/(tag+"_factors.csv"))
    spans=suspected_windows()
    rows=[]
    windows=[]
    trials={}
    portfolio={}
    if tag=="test":
        subs={k:x[(x.t>=WINS[k][0])&(x.t<WINS[k][1])].reset_index(drop=True) for k in ("early","qlib")}
    for key in NAMES:
        row,t,c=book.run(x,key,tag,OUT)
        row.update(inference_row(t,c,l))
        row.update(worst(t,spans))
        portfolio[key]=t
        trials[key]=ledger.daily(c)
        controls=market.regress(trials[key],fx)
        controls["factor_n"]=controls.pop("n")
        row.update(controls)
        row.update(pass_valid=bool(v.loc[key,"pass_valid"]))
        if tag=="test":
            for sub in ("early","qlib"):
                u,*_=book.run(subs[sub],key,sub,OUT)
                row[sub+"_return"]=u["ret"]
                windows.append(u)
                if sub=="qlib":
                    row.update(minute=u["worst_min"],missing_minutes=u["lost_mark"])
        rows.append(row)
        print("Reviewed",tag,key,flush=True)
    d=pd.DataFrame(rows)
    d["holm"]=inference.holm(d.raw)
    d.to_csv(OUT/(tag+".csv"),index=False)
    if windows:
        pd.DataFrame(windows).to_csv(OUT/"windows.csv",index=False)
    ol=[(a,b,overlap(portfolio[a],portfolio[b])) for a,b in itertools.combinations(NAMES,2)]
    pd.DataFrame(ol,columns=["a","b","fraction"]).to_csv(OUT/(tag+"_overlap.csv"),index=False)
    pairs(trials,tag)


def reasons(r):
    common={"100笔":r.n>=100,"30币":r.coins>=30,"60日":r.days>=60,"净收益":r.ret>0,
            "联合压力":r.stress>0,"去正资金费":r.no_credit>0,"去最佳币":r.drop_coin>0,
            "去最佳周":r.drop_week>0,"异常单全损":r.worst_bad>0,"四因子下界":r.lo_bp>0,
            "容量":r.over_volume==r.stress_over==0,"Holm":r.holm<=.05}
    if r.tag=="test":
        common.update({"验证":r.pass_valid,"前八月":r.early_return>0,"Qlib":r.qlib_return>0,"分钟不利":r.minute>0})
    return [name for name,ok in common.items() if not ok]


def decision():
    a,b=[pd.read_csv(OUT/(tag+".csv")) for tag in ("test","external")]
    assert list(a.key)==list(b.key)==list(NAMES)
    overlaps={}
    for tag in ("test","external"):
        for q in pd.read_csv(OUT/(tag+"_overlap.csv")).itertuples():
            overlaps[q.a,q.b]=max(overlaps.get((q.a,q.b),0),q.fraction)
    accepted=[]
    rows=[]
    for r,s in zip(a.itertuples(),b.itertuples()):
        primary=reasons(r)
        early=reasons(s)
        dup=False
        if not primary and not early:
            dup=any(overlaps[k,r.key]>.5 or (k in "GKL" and r.key in "GKL") for k in accepted)
            if not dup:
                accepted.append(r.key)
        rows.append(dict(key=r.key,name=NAMES[r.key],valid=r.pass_valid,main=r.ret,main_holm=r.holm,
                         external=s.ret,external_holm=s.holm,failed_main=" / ".join(primary),
                         failed_external=" / ".join(early),duplicate=dup,passed=r.key in accepted))
    f=pd.DataFrame(rows)
    f.to_csv(OUT/"final.csv",index=False)
    (OUT/"accepted.json").write_text(json.dumps(accepted),encoding="utf-8")
    print("Accepted",accepted,flush=True)


def example():
    x=learn.read_scores("case")
    assert x.sym.eq(CASE).all()
    x.to_parquet(OUT/"case_scores.parquet",index=False)
    rows=[book.run(x,k,"case",OUT)[0] for k in NAMES]
    pd.DataFrame(rows).to_csv(OUT/"case.csv",index=False)


if __name__=="__main__":
    for cmd in sys.argv[1:]:
        print("Start",cmd,flush=True)
        if cmd=="method":
            lock_method()
        elif cmd in ("recent","history"):
            lock_input(cmd)
            train(cmd)
        elif cmd=="validate":
            validation()
        elif cmd=="freeze":
            freeze()
        elif cmd in ("test","external"):
            check()
            review(cmd)
        elif cmd=="decide":
            decision()
        elif cmd=="case":
            assert (OUT/"final.csv").exists()
            example()
        else:
            raise ValueError(cmd)
