"""Reconcile unavailable minute VWAPs on the fixed Qlib orders without altering the decision."""
from pathlib import Path
import sys,shutil,tempfile
import pandas as pd
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/"v4"))
import minutes as m
from base import digest
assert Path(m.__file__).resolve()==root.parent/"v4/minutes.py"
m.HERE=root/"diagnostics"/"minutes"
m.RAW=m.HERE/"raw"
m.RAW.mkdir(parents=True,exist_ok=True)
m.OUT=root/"output"
if __name__=="__main__":
    windows,_=m.windows()
    for sym,tick in windows.itertuples(index=False):
        for i in (0,5):
            dt=m.day(m.MS+(int(tick)*5+i)*m.MIN)
            p=root.parent/"v4/minutes/raw"/f"{sym}-1m-{dt}.zip"
            if not p.exists(): p=root.parent/"v7/diagnostics/minutes/raw"/p.name
        if p.is_file() and not (m.RAW/p.name).exists():
                shutil.copyfile(p,m.RAW/p.name)
    m.main()
    target=root/"diagnostics"/"minute_supplement.csv"
    # Reuse V4 pricing in a temporary folder to keep V8 account results immutable.
    with tempfile.TemporaryDirectory(dir=root,prefix="v8_minute_") as tmp:
        cache=Path(tmp)
        (cache/"qlib").mkdir()
        for original in [m.OUT/"final.csv",*(m.OUT/"qlib").glob("*_trades.parquet")]:
            shutil.copyfile(original,cache/original.relative_to(m.OUT))
        m.OUT=cache
        m.supplements()
        result=cache/target.name
        if target.exists():
            assert digest(target)==digest(result)
        else:
            shutil.copyfile(result,target)
        m.OUT=root/"output"
    allrows=pd.read_csv(target)
    keys=pd.read_csv(m.OUT/"test.csv")
    assert allrows.key.tolist()==keys.key.tolist()
    assert (allrows.earlier_missing==keys.missing_minutes).all()
    assert (allrows.remaining<=allrows.earlier_missing).all()
    manifests=pd.read_csv(m.HERE/"manifest.csv")
    for r in manifests.itertuples():
        if r.rows:
            assert digest(m.RAW/Path(r.key).name)==r.sha256
    print(allrows.to_string(index=False))
