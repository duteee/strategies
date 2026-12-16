"""V5 isolated research root, locked V4 clock and ledger, no execution connection."""
from pathlib import Path
import sys,os,hashlib,json
sys.dont_write_bytecode=True
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
HOME=Path(__file__).resolve().parent
V4=HOME.parent/"v4"
sys.path.insert(0,str(V4))
import base as b
from base import DAY,tick,date,WINS,CASE,START,END,bars,C,Q,H,L,O,VW,RATE,MARK,B,N,names,EXCLUDE,digest,np,pd
SEED=517037
OUT=HOME/"output"
FIT=HOME/"fit"
OUT.mkdir(exist_ok=True)
FIT.mkdir(exist_ok=True)
def lock(path,files):
    files=sorted(set(Path(p).resolve() for p in files))
    doc="".join(digest(p)+" "+Path(os.path.relpath(p,HOME)).as_posix()+"\n" for p in files)
    if path.exists():
        assert path.read_text(encoding="utf-8")==doc,path
    else:
        path.write_text(doc,encoding="utf-8",newline="\n")
    print(path.name,len(files),digest(path),flush=True)

def check(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        h,p=line.split(" ",1)
        assert digest(HOME/p)==h,p

def source(tag):
    return "history" if tag=="external" else "recent"

def submask(x):
    d=pd.DataFrame(dict(sym=x.sym,day=x.t//DAY)).drop_duplicates()
    take={(s,k) for s,k in d.itertuples(index=False,name=None) if s==CASE or
           int(hashlib.sha256((s+str(date(k*DAY).date())).encode()).hexdigest(),16)%10==0}
    return np.array([(s,k) in take for s,k in zip(x.sym,x.t//DAY)])
