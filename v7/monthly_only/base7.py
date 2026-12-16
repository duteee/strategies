"""Read-only imports from locked research snapshots. No trading interfaces."""
from pathlib import Path
import sys,os,json,hashlib,itertools
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
V6=ROOT.parent/"v6"
sys.path.insert(0,str(V6))
from shared6 import (ctx,PRIOR,np,pd,b,DAY,WINS,START,END,CASE,V4,digest,date,tick,bars,C,H,Q,VW,RATE,MARK,
                     study,controls,fit_tree,targets,experiment,FOLDS,SYMT,CASH,TAGS)
from context import B,N,O,L,EXCLUDE,names
from clock.causal import compute
from concurrent.futures import ThreadPoolExecutor
from extend import patched
from functools import lru_cache

DATA=ROOT/"data"
OUT=ROOT/"output"
FIT=ROOT/"fit"
DIAG=ROOT/"diagnostics"
for p in (DATA,OUT,FIT,DIAG):
    p.mkdir(exist_ok=True)
META=["sym","t","stage","px","amount","depth","vol288"]
KIND=["ignite","reject","roll","cool","pre","post"]
SEED=197103
HOURS=(6,24,48)
def seal(path,items):
    fs=sorted(set(Path(p).resolve() for p in items))
    text="".join(digest(p)+" "+Path(os.path.relpath(p,ROOT)).as_posix()+"\n" for p in fs)
    if path.is_file():
        assert path.read_text(encoding="utf8")==text,path
    else:
        with path.open("x",encoding="utf-8",newline="\n") as f:
            f.write(text)
    print(path.name,len(fs),digest(path),flush=True)

def verify(path):
    for line in path.read_text(encoding="utf8").splitlines():
        h,p=line.split(" ",1)
        assert digest(ROOT/p)==h,p

def files(path):
    return sorted(p for p in path.rglob("*") if p.is_file())

def source(tag):
    return "history" if tag=="external" else "recent"

def allowed(src):
    return [s for s in names(src) if s not in EXCLUDE and s not in {"BTCUSDT","ETHUSDT"}]

def premium(src,s):
    path=ROOT/"premium"/src/(s+".npy")
    if not path.exists():
        return np.full(END[src]-START[src],np.nan,np.float32)
    a=np.load(path,mmap_mode="r",allow_pickle=False)
    assert a.shape==(END[src]-START[src],)
    return a
