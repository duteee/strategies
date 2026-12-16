"""Unified UTC clock. Only historical public files and a fixed local Qlib snapshot are read."""
from pathlib import Path
import hashlib,sys,os,json
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
V2=ROOT.parent/"v2"
V3=ROOT.parent/"v3"
sys.dont_write_bytecode=True
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
sys.path.append(str(V2))
import numpy as np
import pandas as pd
import data as old
import ledger,market,inference
from data import O,H,L,C,Q,VW,LATE,RATE,MARK,DAY,tick,date,CASE
from ext.exclusions import EXCLUDE as SHARED_EXCLUDE
EXCLUDE=SHARED_EXCLUDE|{"ANTHROPICUSDT","DEFIUSDT","USDCUSDT"}

B,N=9,10
DIR={"recent":ROOT/"recent","history":ROOT/"prices"}
STORE=ROOT/"data"
OUT=ROOT/"output"
MODELS=ROOT/"models"
for d in [DIR["recent"],STORE,OUT,MODELS]:
    d.mkdir(exist_ok=True)
SEED=723741
START={"recent":0,"history":tick("2021-01-01")}
END={"recent":tick("2026-12-14"),"history":0}
WINS=dict(old.WINDOWS)
WINS.update(case=(tick("2026-11-28"),END["recent"]),external=(tick("2022-01-01"),0))
def digest(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def seal(target,files):
    items=sorted(set(Path(p).resolve() for p in files))
    entry="".join(digest(p)+" "+Path(os.path.relpath(p,ROOT)).as_posix()+"\n" for p in items)
    if target.exists():
        if target.read_text(encoding="utf-8")!=entry:
            raise RuntimeError("Lock mismatch "+str(target))
    else:
        target.write_text(entry,encoding="utf-8",newline="\n")
    print(target.name,len(items),digest(target),flush=True)

def verify(target):
    for row in target.read_text(encoding="utf-8").splitlines():
        h,name=row.split(" ",1)
        assert digest(ROOT/name)==h,name

def panel(tag):
    return "history" if tag in ("external","history") or tag.startswith("ext_") else "recent"

def start(tag):
    return START[panel(tag)]

def names(tag):
    return pd.read_csv(DIR[panel(tag)]/"quality.csv").sym.to_list()

@lru_cache(32)
def bars(tag,sym):
    p=panel(tag)
    z=np.load(DIR[p]/(sym+".npy"),mmap_mode="r")
    assert z.shape==(END[p]-START[p],11)
    return z

# Route only the read operations of the reused ledger. All old files are read-only.
ledger.WINDOWS=WINS
ledger.panel=panel
ledger.start=start
ledger.bars=bars
from types import SimpleNamespace
market.data=SimpleNamespace(**{**vars(old),"EXCLUDE":EXCLUDE,"WINDOWS":WINS,"start":start,"names":names,"bars":bars})
