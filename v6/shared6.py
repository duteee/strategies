"""Versioned research only. V4 supplies the ledger, V5 supplies snapshots. Neither tree is written."""
from pathlib import Path
import sys,json,os,itertools
HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/"v5"
sys.dont_write_bytecode=True
sys.path.insert(0,str(PRIOR))
import context as ctx
from context import np,pd,b,DAY,WINS,START,END,CASE,V4,digest,date,tick,bars,C,H,Q,VW,RATE,MARK
import study,book,controls,fit_tree,targets,experiment
FOLDS=fit_tree.FOLDS
STORE=HERE/"output"
MODEL=HERE/"models"
LABELS={"Mirror":"原选股反手空","Down":"下跌概率空","Switch":"两阶段双向","Neural":"时序双向",
        "Fade":"再加速或收复空","Break":"冲高破位空","Guard":"过滤挤空后做空",
        "PathLong":"路径模型多","PathShort":"路径模型空","PathBoth":"路径模型双向"}
PAIRS=[("Switch","Split"),("Neural","Temporal"),("PathBoth","PathLong")]
SYMT=["sym","t"]
CASH=b.ledger.CASH
SEED=681731
TAGS=["valid","external","test"]
METHOD=HERE/"method.sha256"
PREDICT=HERE/"predictions.sha256"
VALID=HERE/"validation.sha256"
AUDIT=HERE/"evaluation.sha256"
def lock(path,items):
    rows=sorted(set(Path(p).resolve() for p in items))
    data="".join(f"{digest(p)} {Path(os.path.relpath(p,HERE)).as_posix()}\n" for p in rows)
    if path.is_file():
        assert path.read_text(encoding="utf8")==data,path
    else:
        with path.open("x",encoding="utf8",newline="\n") as fh:
            fh.write(data)
    print(path.name,len(rows),digest(path),flush=True)

def verify(path):
    for row in path.read_text(encoding="utf8").splitlines():
        h,name=row.split(" ",1)
        assert digest(HERE/name)==h,name

def files(root):
    return [p for p in root.rglob("*") if p.is_file()]

def freeze():
    assert digest(HERE/"protocol.md")== (HERE/"protocol.sha256").read_text().strip()
    ctx.check(study.METHOD)
    ctx.check(study.PREDICT)
    ctx.check(study.FINAL)
    b.verify(V4/"method.sha256")
    items=[HERE/k for k in ("protocol.md","protocol.sha256","shared6.py","train6.py","run6.py")]
    items.extend([PRIOR/k for k in ("release.sha256","context.py","fit_tree.py","study.py","features.parquet",
                                    "method.sha256","predictions.sha256","evaluation.sha256")])
    for src in ["history","recent"]:
        items.extend([V4/"data"/(src+k+".parquet") for k in ["_events","_development"]])
        items.append(PRIOR/(src+"_dev.parquet"))
    for tag in ["external","test"]:
        items.extend(PRIOR/"output"/(tag+k+".csv") for k in ("","_factors"))
        items.extend(PRIOR/"output"/tag/(k+"_daily.csv") for k in ("Split","Temporal"))
    items.extend(PRIOR/"output"/tag/"Direct_trades.parquet" for tag in TAGS)
    lock(METHOD,items)
