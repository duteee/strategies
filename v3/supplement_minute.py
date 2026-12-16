"""Minute sensitivity for fixed orders with missing original late VWAP only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import io
import json
import sys
import zipfile
import numpy as np
import pandas as pd

from common import ROOT, V2, OUT
HERE=ROOT/"minutes"
HERE.mkdir(exist_ok=True)
from data import MS, VW, LATE, start, bars, sha, WINDOWS
from ext.fetch import get, BASE

MIN=60_000
RTOL=2e-6
RAW=HERE/'raw'


def windows():
    tables=[]
    metadata=[]
    paths=sorted((OUT/'qlib').glob('*_trades.parquet'))
    assert paths
    for path in paths:
        # No return, strategy, price or direction column enters this diagnostic.
        x=pd.read_parquet(path).reindex(columns=['sym','enter','leave','late_loss'])
        if x.empty:
            metadata.append((path.name,sha(path),0,0))
            continue
        rows=x[x.late_loss.isna()]
        metadata.append((path.name,sha(path),len(x),len(rows)))
        for column in ('enter','leave'):
            tables.append(rows[['sym',column]].rename(columns={column:'tick'}))
    source=pd.DataFrame(metadata,columns=['ledger','sha256','orders','affected'])
    source.to_csv(HERE/'inputs.csv',index=False)
    w=pd.concat(tables,ignore_index=True) if tables else pd.DataFrame(columns=['sym','tick'])
    w['sym']=w.sym.astype(str)
    w=w.drop_duplicates().sort_values(['sym','tick']).reset_index(drop=True)
    assert w.tick.between(WINDOWS['qlib'][0],WINDOWS['qlib'][1]-1).all()
    return w,source


def day(ms):
    return pd.Timestamp(ms,unit='ms',tz='UTC').date().isoformat()


def read_day(item):
    sym,d=item
    fname=f'{sym}-1m-{d}.zip'
    key=f'data/futures/um/daily/klines/{sym}/1m/{fname}'
    p=RAW/fname
    cache=V2/'minutes'/'raw'/fname
    body=p.read_bytes() if p.exists() else cache.read_bytes() if cache.is_file() else get(BASE+key)
    if not body:
        return (sym,d,0,0,'404',key),{}
    with zipfile.ZipFile(io.BytesIO(body)) as ar:
        assert ar.namelist()==[fname[:-4]+'.csv'] and ar.testzip() is None
        read=io.BytesIO(ar.read(ar.namelist()[0]))
        x=pd.read_csv(read,usecols=['open_time','volume','quote_volume'])
    if not p.exists():
        p.with_suffix('.part').write_bytes(body)
        p.with_suffix('.part').replace(p)
    times=x.open_time.to_numpy(dtype=np.int64)
    assert (times%MIN==0).all() and (np.diff(times)>0).all()
    assert day(int(times.min()))==d==day(int(times.max()))
    v=x[['quote_volume','volume']].to_numpy(dtype=float)
    assert np.isfinite(v).all() and (v>=0).all()
    return (sym,d,len(x),len(body),sha256(body).hexdigest(),key),dict(zip(times,v))


def avg(a):
    if not np.isfinite(a).all() or a[:,1].sum()<=0 or a[:,0].sum()<=0:
        return np.nan
    return a[:,0].sum()/a[:,1].sum()


def main():
    RAW.mkdir(exist_ok=True)
    w,sources=windows()
    needed=sorted({(s,day(MS+int(k)*5*MIN+i*MIN)) for s,k in w.itertuples(index=False) for i in (0,5)})
    with ThreadPoolExecutor(8) as pool:
        objects=list(pool.map(read_day,needed))
    pd.DataFrame([r for r,_ in objects],columns=['sym','date','rows','bytes','sha256','key']).to_csv(HERE/'manifest.csv',index=False)
    blobs={(r[0],r[1]):b for r,b in objects}
    rows=[]
    for sym,tick in w.itertuples(index=False):
        t=MS+5*int(tick)*MIN
        stamps=[t+n*MIN for n in range(6)]
        nums=np.array([blobs[(sym,day(k))].get(k,[np.nan,np.nan]) for k in stamps])
        base,late=avg(nums[:5]),avg(nums[1:])
        original=bars('test',sym)[tick-start('test')]
        v=float(original[VW])
        l=float(original[LATE])
        diff=abs(base/v-1) if np.isfinite(v) and v>0 else np.nan
        gap=abs(late/l-1) if np.isfinite(l) and l>0 else np.nan
        ok=bool(np.isfinite(base) and np.isfinite(late) and diff<=RTOL and (not np.isfinite(l) or gap<=RTOL))
        rows.append((sym,tick,base,late,ok,v,l,diff,gap,int((~np.isfinite(nums[:,0])).sum()),pd.Timestamp(t,unit='ms',tz='UTC')))
    report=pd.DataFrame(rows,columns='sym tick base late ok original original_late base_rel_error late_rel_error missing_minutes utc'.split())
    report.to_csv(HERE/'checks.csv',index=False)
    report[['sym','tick','base','late','ok']].to_csv(HERE/'coverage.csv',index=False)
    assert not report.duplicated(['sym','tick']).any() and len(w)==len(report)
    summary=dict(orders=int(sources.orders.sum()),affected=int(sources.affected.sum()),archives=len(objects),
                 unavailable=sum(r[4]=='404' for r,b in objects),syms=report.sym.nunique(),windows=len(report),
                 ok=int(report.ok.sum()),missing_minutes=int(report.missing_minutes.sum()),relative_tolerance=RTOL,
                 worst_base=float(report.base_rel_error.max()) if report.base_rel_error.notna().any() else None,known_late=int(report.original_late.notna().sum()),
                 worst_late=float(report.late_rel_error.max()) if report.late_rel_error.notna().any() else None)
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(summary)
    print(report.loc[~report.ok.astype(bool),['sym','tick','base_rel_error','missing_minutes']].head(12).to_string(index=False))


def supplements():
    docs=[]
    minutes=HERE/"coverage.csv"
    if minutes.exists():
        m=pd.read_csv(minutes)
        assert not m.duplicated(["sym","tick"]).any()
        m=m.set_index(["sym","tick"])
    for k in pd.read_csv(OUT/("final.csv" if OUT.name=="output" else "exploratory.csv")).key.unique():
        z=pd.read_parquet(OUT/"qlib"/(k+"_trades.parquet"))
        losses=z.late_loss.to_numpy(copy=True) if len(z) else np.array([])
        lacking=np.flatnonzero(np.isnan(losses))
        if minutes.exists():
            for i in lacking:
                r=z.iloc[i]
                t=(r.sym,r.enter)
                u=(r.sym,r.leave)
                if t in m.index and u in m.index and bool(m.loc[t,"ok"]) and bool(m.loc[u,"ok"]):
                    left,right=m.loc[t],m.loc[u]
                    if not np.allclose([left.base,right.base],[r.p0,r.p1],rtol=3e-6,atol=0):
                        continue
                    losses[i]=r.qty*(max(0,r.side*(left.late-r.p0))+max(0,r.side*(r.p1-right.late)))
        net=np.where(np.isfinite(losses),z.pnl-losses,np.minimum(z.pnl,-z.nominal)) if len(z) else np.array([])
        docs.append(dict(key=k,earlier_missing=len(lacking),remaining=int(np.isnan(losses).sum()),
                         total=len(z),updated=net.sum()/100000))
    pd.DataFrame(docs).to_csv(OUT/"minute_supplement.csv",index=False)


if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv[1] in ("pairs","continuation")
        OUT=OUT/"diagnostics"/sys.argv[1]
        HERE=OUT/"minutes"
        HERE.mkdir(exist_ok=True)
        RAW=ROOT/"minutes"/"raw"
    main()
    supplements()
