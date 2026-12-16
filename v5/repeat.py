"""Isolate regeneration from the frozen originals, compare file hashes and numeric tensors."""
from context import *
import tempfile
import study, fit_tree

def compare(paths,src,other):
    gaps=[]
    n=0
    for p in paths:
        if not p.is_file():
            continue
        q=other/p.relative_to(src)
        assert q.is_file(),q
        n+=1
        if digest(p)==digest(q):
            continue
        if p.suffix==".pt":
            import temporal
            torch=temporal.torch
            f,g=[torch.load(k,weights_only=True,map_location="cpu") for k in (p,q)]
            assert f.keys()==g.keys() and all(torch.equal(f[k],g[k]) for k in f)
        elif p.suffix==".parquet":
            pd.testing.assert_frame_equal(pd.read_parquet(p),pd.read_parquet(q),check_exact=True)
        elif p.suffix==".csv":
            pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(q),check_exact=True)
        else:
            raise ValueError(str(p))
        gaps.append(p.relative_to(src).as_posix())
    assert n>0
    return dict(total=n,byte_identical=n-len(gaps),exact_numeric_only=gaps)


def compare_run(action):
    check(study.METHOD)
    check(study.PREDICT)
    with tempfile.TemporaryDirectory(dir=HOME,prefix="replicate5_") as temp:
        f=Path(temp).resolve()
        assert f.parent==HOME.resolve() and f.name.startswith("replicate5_")
        if action=="train":
            for src in ("history","recent"):
                fit_tree.fit(src,f)
            stats=compare(FIT.rglob("*"),FIT,f)
        elif action=="account":
            check(study.FINAL)
            study.validate(f)
            for tag in ("external","test"):
                study.review(tag,f)
            study.decide(f)
            study.case(f)
            paths=[p for p in OUT.rglob("*") if p.relative_to(OUT).parts[0] not in {"diagnostics","micro"}]
            stats=compare(paths,OUT,f)
        elif action=="micro":
            import micro
            micro.run(f,repeat=True)
            stats=compare(micro.RESULT.rglob("*"),micro.RESULT,f)
        else:
            raise ValueError(action)
    stats.update(method=digest(study.METHOD),predictions=digest(study.PREDICT))
    (HOME/f"replication_{action}.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(action,stats,flush=True)

if __name__=="__main__":
    compare_run(sys.argv[1])
