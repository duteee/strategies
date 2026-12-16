"""Close the V4 five-minute taker archive coverage gap under V5's 6% filter."""
from context import *
from stages import high,low,total
import assemble,zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
DEC=HOME/"dec"
BEGIN=tick("2026-12-01")

def needed():
    tasks=set()
    for sym in names("recent"):
        if sym in EXCLUDE or sym in ("BTCUSDT","ETHUSDT"):
            continue
        a=bars("recent",sym)[BEGIN-DAY:]
        m=high(a[:,H].astype(float),DAY)/low(a[:,L].astype(float),DAY)
        q=a[:,Q]
        ix=np.flatnonzero((m>1.0599)&(q>=49990)&(total(q,12)>=999900)&(np.arange(len(a))>=DAY))
        miss=total(~np.isfinite(a[:,B]),48)
        for i in ix[miss[ix]>0]:
            for d in set([(i-DAY)//DAY,(i-DAY-47)//DAY]):
                if d>=0 and not np.isfinite(a[(d+1)*DAY:(d+2)*DAY,B]).any():
                    tasks.add((sym,str(date(BEGIN+d*DAY).date())))
    return sorted(tasks)

def fetch():
    tasks=needed()
    DEC.mkdir(exist_ok=True)
    assemble.DEC=DEC
    print("additional requests",len(tasks),flush=True)
    with ThreadPoolExecutor(6) as executor:
        rows=list(executor.map(assemble.grab,tasks))
    manifest=pd.DataFrame(rows,columns=["sym","day","sha256","file"])
    manifest["file"]=[os.path.relpath(V4/p,HOME).replace("\\","/") if p else "" for p in manifest.file]
    manifest.to_csv(DEC/"manifest.csv",index=False)
    _lookup.cache_clear()
    rec=[]
    for sym in manifest.sym.unique():
        q=bars("recent",sym)[BEGIN:]
        a=patched("recent",sym)[BEGIN:]
        rec.append((sym,int(np.isfinite(a[:,B]).sum()-np.isfinite(q[:,B]).sum())))
    print("missing",manifest.sha256.eq("404").sum(),"supplemented",sum(i[1] for i in rec))

@lru_cache
def _lookup():
    f=pd.read_csv(DEC/"manifest.csv")
    return {s:list(g.itertuples(index=False)) for s,g in f.groupby("sym")}

def patched(src,sym):
    a=bars(src,sym)
    if src=="history" or sym not in _lookup():
        return a
    x=a.copy()
    for row in _lookup()[sym]:
        if row.sha256=="404":
            continue
        p=HOME/row.file
        assert digest(p)==row.sha256
        z=pd.read_csv(p,compression="zip",usecols=["open_time","quote_volume","count","taker_buy_quote_volume"])
        j=((z.open_time.values-b.old.MS)//300000).astype(int)
        assert np.array_equal(z.open_time.values,b.old.MS+300000*j)
        assert (np.diff(j)>0).all() and j.min()>=BEGIN and j.max()<END[src]
        assert (date(j).strftime("%Y-%m-%d")==row.day).all()
        q=z.quote_volume.values
        v=z.taker_buy_quote_volume.values
        assert (v>=0).all() and (v<=q+.05).all()
        same=np.isclose(q,a[j,Q],rtol=3e-5,atol=.05)
        ix=j[same]
        assert not np.isfinite(a[ix,B]).any()
        x[ix,B]=v[same]
        x[ix,N]=z["count"].values[same]
    return x

if __name__=="__main__":
    fetch()
