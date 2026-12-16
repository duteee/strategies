"""Study of timing given the same information, nominations and reservations."""
from pathlib import Path
from functools import lru_cache
import sys
sys.dont_write_bytecode=True
HOME=Path(__file__).resolve().parent
V7=HOME.parent/"v7"
sys.path.insert(0,str(V7))
from rules7 import *
from proxy7 import attach
import ledger7
from unittest.mock import patch
from contextlib import ExitStack
RESULT=HOME/"output"
MODEL=HOME/"fit"
for d in (RESULT,MODEL): d.mkdir(exist_ok=True)
SPEC=HOME/"method.sha256"
PRED=HOME/"predictions.sha256"
LOCK=HOME/"validation.sha256"
DONE=HOME/"evaluation.sha256"
VSET=["Span","Switch","Exit","Now","Late"]
KEYS=[key+side for key in VSET for side in ("S","L")]
COMPARE=[("Switch"+side,k+side) for side in ("S","L") for k in ("Now","Late")]+[("ExitS","Fade"),("ExitL","Start")]
BASE={"S":"Fade","L":"Start"}
FEATURES=json.loads((FIT/"frozen/design.json").read_text())["features"]
assert len(FEATURES)==128 and not {"sym","t","px","stage","fold"}.intersection(FEATURES)
def hours8(k):
    return 5 if k.startswith("Span") else 24*12 if k.startswith("Exit") else 72
def pack(p,items):
    fs=sorted(set(Path(t).resolve() for t in items))
    doc="".join(digest(q)+" "+Path(os.path.relpath(q,HOME)).as_posix()+"\n" for q in fs)
    if p.exists(): assert p.read_text()==doc,p
    else:
        with p.open("x",encoding="utf8",newline="\n") as f: f.write(doc)
    print(p.name,len(fs),digest(p),flush=True)
def require(*pp):
    for h in pp:
        for t in h.read_text(encoding="utf8").splitlines():
            v,k=t.split(" ",1)
            assert digest(HOME/k)==v,k
def fixed():
    verify(V7/"release.sha256")
    items=[HOME/p for p in ("protocol.md","base8.py","fit8.py","run8.py","test8.py")]
    items.extend([V7/"release.sha256",V7/"ledger7.py",V7/"rules7.py",V7/"proxy7.py",
                  V4/"experiment.py",PRIOR/"study.py",V4.parent/"v2/ledger.py",V4.parent/"v2/inference.py"])
    for h in [FROZEN,SETUP,VALID,TESTED,*[V7/f"{s}_{w}.sha256" for s in ("history","recent") for w in ("inputs","predictions")]]:
        verify(h)
        items.append(h)
    for tag in ("external","test"):
        items.extend([d/"output"/(tag+".csv") for d in (V7,V6,PRIOR)])
        items.append(PRIOR/"output"/f"{tag}_factors.csv")
        items.extend(OUT/tag/f"{k}_daily.csv" for k in BASE.values())
    pack(SPEC,items)
