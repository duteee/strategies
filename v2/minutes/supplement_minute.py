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

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from data import ROOT, MS, VW, LATE, start, bars, sha, WINDOWS
from ext.fetch import get, BASE

MIN=60_000
RTOL=2e-6
RAW=HERE/'raw'


def windows():
    tables=[]
    metadata=[]
    paths=sorted((ROOT/'results/replays/qlib').glob('*_trades.parquet'))
    assert paths
    for path in paths:
        # No return, strategy, price or direction column enters this diagnostic.
        x=pd.read_parquet(path,columns=['sym','enter','leave','late_loss'])
        rows=x[x.late_loss.isna()]
        metadata.append((path.name,sha(path),len(x),len(rows)))
        for column in ('enter','leave'):
            tables.append(rows[['sym',column]].rename(columns={column:'tick'}))
    source=pd.DataFrame(metadata,columns=['ledger','sha256','orders','affected'])
    source.to_csv(HERE/'inputs.csv',index=False)
    w=pd.concat(tables,ignore_index=True)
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
    body=p.read_bytes() if p.exists() else get(BASE+key)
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
                 worst_base=float(report.base_rel_error.max()),known_late=int(report.original_late.notna().sum()),
                 worst_late=float(report.late_rel_error.max()) if report.late_rel_error.notna().any() else None)
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(summary)
    print(report.loc[~report.ok,['sym','tick','base_rel_error','missing_minutes']].head(12).to_string(index=False))


if __name__=='__main__':
    main()
