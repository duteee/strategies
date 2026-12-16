"""Independent working roots for each retraining and complete primary accounting replay."""
import tempfile
from base import *
import targets,learn,book,experiment as exp


def compare(paths,dest):
    identical=count=0
    for f in paths:
        g=dest/f.relative_to(ROOT)
        assert g.is_file(),g
        if digest(f)==digest(g):
            identical+=1
        elif f.suffix==".parquet":
            pd.testing.assert_frame_equal(pd.read_parquet(f),pd.read_parquet(g),check_exact=True)
        elif f.suffix==".csv":
            pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(g),check_exact=True)
        else:
            raise ValueError(str(g))
        count+=1
    assert count>0
    print("Compared",count,"byte-identical",identical,flush=True)
    return {"n":count,"bytes":identical}


def train(source,folder):
    exp.verify(exp.source_lock(source))
    exp.verify(exp.predicted_lock(source))
    dest=folder/"data"
    dest.mkdir()
    learn.STORE=dest
    learn.MODELS=book.MODELS=folder/"models"
    x=targets.load_events(source)
    right=WINS["test"][0] if source=="recent" else tick("2024-01-01")
    samples=x[x.t+DAY+3<=right].reset_index(drop=True)
    y,_=targets.responses(samples,source,right)
    name=source+"_development.parquet"
    pd.concat([samples[["sym","t"]],y],axis=1).to_parquet(dest/name,index=False)
    data=[STORE/name]
    files=[]
    learn.fit(source)
    for key,details in learn.FOLDS.items():
        if details[0]!=source:
            continue
        data.append(STORE/f"{key}_scores.parquet")
        files+=sorted(p for p in (MODELS/key).glob("*") if p.is_file())
    return dict(models=compare(files,folder),data=compare(data,folder),lock=digest(exp.predicted_lock(source)))


def account(tag,dest):
    exp.check()
    exp.OUT=dest/"output"
    exp.OUT.mkdir()
    items=[]
    if tag=="valid":
        exp.validation()
        items.append(OUT/"validation.csv")
        windows=["valid"]
    else:
        (exp.OUT/"validation.csv").write_bytes((OUT/"validation.csv").read_bytes())
        exp.review(tag)
        items+=[OUT/f"{tag}{suffix}.csv" for suffix in ("","_overlap","_exits","_factors")]
        windows=[tag]
        if tag=="test":
            windows+=["early","qlib","case"]
            items+=[OUT/"windows.csv",OUT/"case.csv",OUT/"case_scores.parquet"]
            exp.example()
    for k in windows:
        items+=sorted(p for p in (OUT/k).glob("*") if p.is_file())
    return dict(replay=compare(items,dest),lock=digest(exp.FINAL))


def recheck(task):
    exp.verify(exp.METHOD)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="check_v4_") as tmp:
        dest=Path(tmp).resolve()
        if dest.parent!=ROOT.resolve() or not dest.name.startswith("check_v4_"):
            raise RuntimeError("Unrecognized verification directory")
        res=train(task,dest) if task in ("recent","history") else account(task,dest)
    (ROOT/f"replica_{task}.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
    print(res,flush=True)


if __name__=="__main__":
    assert len(sys.argv)==2 and sys.argv[1] in ("recent","history","valid","test","external")
    recheck(sys.argv[1])
