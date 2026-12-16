"""Read historical month inventory incl. inactive names. Fill missing public zip cache only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
from pathlib import Path
import zipfile
import pandas as pd
from ext.fetch import get, BASE, PFX
HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "cache"
STORE = HERE / "supplement"


def path(sym, month, key):
    name = f"{sym}-{month}.zip"
    if month < "2025-07":
        return HERE/"ext"/key/name
    old = CACHE/"public"/key/name
    if old.is_file():
        return old
    return STORE/key/name


def task(item):
    s,m,k=item
    f=path(s,m,k)
    if f.is_file():
        b=f.read_bytes()
    else:
        sub = f"klines/{s}/5m" if k=="5m" else f"fundingRate/{s}"
        b = get(BASE+PFX+sub+f"/{s}-{k}-{m}.zip")
        if not b:
            return *item,0,"404"
        with zipfile.ZipFile(io.BytesIO(b)) as archive:
            assert archive.testzip() is None and len(archive.namelist())==1
        f.with_suffix(".tmp").write_bytes(b)
        f.with_suffix(".tmp").replace(f)
    return *item,len(b),sha256(b).hexdigest()


if __name__=="__main__":
    keys=("5m","fundingRate")
    for k in keys:
        (STORE/k).mkdir(parents=True,exist_ok=True)
    months=pd.read_csv(HERE/"ext/later.csv")
    tasks=[(s,m,k) for s,m in months.itertuples(index=False) for k in keys]
    print("Missing",sum(not path(*t).is_file() for t in tasks),"of",len(tasks),flush=True)
    tasks.sort(key=lambda x:(x[1],x[0]))
    results=[]
    with ThreadPoolExecutor(6) as pool:
        for i,res in enumerate(pool.map(task,tasks)):
            results.append(res)
            if (i+1)%1000==0:print(i+1, res[1], flush=True)
    df=pd.DataFrame(results,columns=["sym","month","field","bytes","sha256"])
    df.to_csv(STORE/"manifest.csv",index=False)
    print("Empty",df[df.bytes==0].groupby(["month","field"]).size())
