"""Local consistency checks for the clock report and recorded hashes."""
from pathlib import Path
import hashlib
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"audit.sha256"


def load(name):
    return pd.read_csv(ROOT/f"{name}.csv")


def check():
    f = load("forecasts").set_index("window")
    s = load("sources")
    a = load("alerts")
    g = load("intervals")
    r = load("persistence")
    e = load("errors")
    primary = f.loc["non_case"]
    u = f.drop(index="non_case")
    assert len(s) == 969 and s.sym.nunique() == 700 and s.rows.sum() == 283186368
    assert s.settlements.sum() == u.settlements.sum() == 2779534
    assert s.loc[~s["case"],"settlements"].sum() == primary.settlements
    assert (u.correct + u.early + u.late + u.missing == u.issued).all()
    assert len(e) == (u.issued-u.correct).sum()
    assert (primary.settlements - (~s["case"]).sum()) == g.loc[g.window=="non_case","instances"].sum()
    assert not g.kind.eq("half_hour").any()
    assert g.loc[g.window.eq("non_case") & g.kind.eq("other"),"instances"].sum()==70
    assert ((a.hits<=a.issued) & (a.hits<=a.actual)).all()
    np.testing.assert_allclose(a.hits/a.issued,a.precision,equal_nan=True)
    np.testing.assert_allclose(a.hits/a.actual,a.recall)
    np.testing.assert_allclose(f.correct/f.issued,f.precision)
    np.testing.assert_allclose(f.correct/f.settlements,f.recall)
    assert (r.loc[r.group=="all"].set_index("window").matched.reindex(f.index)==f.correct).all()
    np.testing.assert_allclose(r.mae_bp,r.absolute_bp/r.matched)
    assert f.loc["test","issued"]==993665 and f.loc["test","correct"]==992823
    assert f.loc["case","correct"]==96 and f.loc["case","settlements"]==96


def manifest():
    rows=[]
    for p in sorted(ROOT.iterdir()):
        if p.is_file() and p!=OUT and p.suffix in (".csv",".py",".md",".sha256"):
            value=hashlib.sha256(p.read_bytes()).hexdigest()
            rows.append(value+" "+p.relative_to(ROOT.parent).as_posix()+"\n")
    doc="".join(rows)
    if not OUT.exists() and sys.argv[1:]==["--seal"]:
        OUT.write_bytes(doc.encode("utf8"))
    assert OUT.read_bytes()==doc.encode("utf8")
    print("Verified",len(rows),"files and clock summaries.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    check()
    manifest()
