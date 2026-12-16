"""Read-only use of the locked V2 prices, execution simulator and statistical definitions."""
from pathlib import Path
import sys,os
from hashlib import sha256
import json

from cohort import ROOT,V2,DAY,BASE,CASE,TAGS

if not __debug__:
    raise RuntimeError("The research controls require Python assertions.")
sys.dont_write_bytecode=True
sys.path.insert(0,str(V2))
if (ROOT/".deps").is_dir():
    sys.path.insert(0,str(ROOT/".deps"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("OMP_NUM_THREADS","3")
import numpy as np
import pandas as pd
import data as history
import ledger, market, inference

OUT=ROOT/"output"
STORE=ROOT/"panels"
MODELS=ROOT/"models"
for folder in (OUT,STORE,MODELS):
    folder.mkdir(exist_ok=True)
HOLD=48
SEED=20261215
WINS={**history.WINDOWS,"case":(history.tick("2026-11-28"),history.tick("2026-12-14"))}
history.WINDOWS["case"]=WINS["case"]


def digest(p):
    h=sha256()
    with open(p,"rb") as fh:
        for buf in iter(lambda:fh.read(2**20),b""):
            h.update(buf)
    return h.hexdigest()


def seal(path,entries):
    s="".join(digest(p)+" "+Path(os.path.relpath(p,ROOT)).as_posix()+"\n" for p in entries)
    if path.exists():
        if path.read_text(encoding="utf-8")!=s:
            raise ValueError("Existing lock differs "+str(path))
    else:
        path.write_text(s,encoding="utf-8")


def verify(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        h,p=line.split(" ",1)
        if digest(ROOT/p)!=h:
            raise ValueError("Input differs "+p)
