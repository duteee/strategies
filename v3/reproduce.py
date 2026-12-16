"""Refit all folds and repeat the main account and statistical evaluation offline in isolation."""
import tempfile
from common import *
import run_experiment as ex
import panels
import learners


def compare(source,dest,items):
    count=identical=0
    for p in items:
        q=dest/p.relative_to(source)
        assert q.is_file(),q
        count+=1
        if digest(p)==digest(q):
            identical+=1
        elif p.suffix==".parquet":
            pd.testing.assert_frame_equal(pd.read_parquet(p),pd.read_parquet(q),check_exact=True)
        elif p.suffix==".csv":
            pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(q),check_exact=True)
        elif p.suffix==".pt":
            import torch
            a,b=(torch.load(f,weights_only=True,map_location="cpu") for f in (p,q))
            assert a.keys()==b.keys()
            for k in a:
                assert torch.equal(a[k],b[k])
        elif p.suffix==".npz":
            with np.load(p) as a,np.load(q) as b:
                assert a.files==b.files
                for key in a.files:
                    np.testing.assert_array_equal(a[key],b[key])
        else:
            raise ValueError("Mismatch "+str(p))
    print("Compared",count,"identical bytes",identical,flush=True)
    return dict(exact=count,bytes=identical)


def main():
    for lock in (ex.DESIGN,ex.DEVELOP,ex.EVALUATION):
        verify(lock)
    report=dict(evaluation_hash=digest(ex.EVALUATION))
    for tag in panels.SOURCES:
        inp=panels.read(tag,types=())
        out=panels.make_labels(tag,inp)
        pd.testing.assert_frame_equal(out,pd.read_parquet(STORE/f"{tag}_labels.parquet"),check_exact=True)
        report[tag+"_labels"]=len(out)
    print("Recomputed training targets",flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="replica_") as temp:
        dest=Path(temp).resolve()
        if dest.parent!=ROOT.resolve() or not dest.name.startswith("replica_"):
            raise RuntimeError("Invalid replica destination")
        learners.STORE=dest/"scores"
        learners.STORE.mkdir()
        learners.MODELS=dest/"models"
        learners.MODELS.mkdir()
        ex.OUT=dest/"output"
        ex.OUT.mkdir()
        # Only fold forecasts and weights are redirected. Original input panels remain read-only.
        learners.fit_all(ex.MAIN)
        learners.fit_all(["N"])
        report["weights"]=compare(MODELS,learners.MODELS,sorted(f for f in MODELS.rglob("*") if f.is_file()))
        report["development_predictions"]=compare(STORE,learners.STORE,
                 [STORE/(fold+"_"+batch+".parquet") for fold in ("jul","oct") for batch in ("main","deep")])
        ex.eligibility()
        ex.stages()
        files=sorted(f for f in OUT.rglob("*") if f.is_file() and "diagnostics" not in f.parts
                     and f.name!="minute_supplement.csv" and f.suffix in {".json",".csv",".parquet"})
        report["evaluation"]=compare(OUT,ex.OUT,files)
    (ROOT/"replication.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    main()
