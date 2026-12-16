"""Verify locally frozen audit inputs and outputs. No account or model-output reader."""
import sys
from pathlib import Path
from hashlib import file_digest
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LOCK=HERE/"audit.sha256"
SCRIPTS=["scan7.py","labels7.py","train7.py","rules7.py","ledger7.py","base7.py","proxy7.py",
         "clock/causal.py","protocol.md","../v2/ledger.py","../v4/stages.py","../v5/dataset.py"]
TABLES=["data/"+src+"_"+suffix for src in ("history","recent") for suffix in
        ("events.parquet","schedule.parquet","premium.parquet","premium.sha256")]
OWN=["synthetic.py","inputs.py","premiums.py","verify.py","README.md","synthetic.json",
     "input_by_symbol.csv","input_summary.csv","premium_by_symbol.csv","premium_summary.csv"]
def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()
def check():
    entries=sorted(SCRIPTS+TABLES+["audit/"+p for p in OWN])
    text="".join(f"{sha(ROOT/k)} {k}\n" for k in entries)
    if sys.argv[1:]==["--seal"]:
        with LOCK.open("x",encoding="utf8",newline="\n") as f:
            f.write(text)
    if text!=LOCK.read_text(encoding="utf8"):
        raise ValueError("Audit source or saved results changed")
    snapshots=0
    for tag in ("history","recent"):
        for line in (ROOT/"data"/(tag+"_premium.sha256")).read_text(encoding="utf8").splitlines():
            h,p=line.split(" ",1)
            if not p.startswith(f"premium/daily_repair/{tag}/") or sha(ROOT/p)!=h:
                raise ValueError(p)
            snapshots+=1
    print("Checked",len(entries),"source/output hashes and",snapshots,"premium arrays.")
if __name__=="__main__":
    check()
