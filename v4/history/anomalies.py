"""Independent denominator sensitivity. Values in suspect time windows are never corrected here."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import zipfile
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc
from catalog import ROOT,MONTHS,fetch
from download import filepath
from quality import KCOLS

NEEDED=['open_time','high','low','volume','quote_volume','taker_buy_volume','taker_buy_quote_volume']
SOURCE=ROOT/'anomaly_samples'


def inspect(r):
    p=filepath(r.sym,r.month,'5m')
    body=p.read_bytes()
    assert sha256(body).hexdigest()==r.sha256
    with zipfile.ZipFile(io.BytesIO(body)) as ar:
        src=ar.read(ar.namelist()[0])
    raw=pc.read_csv(io.BytesIO(src),read_options=pc.ReadOptions(use_threads=False,skip_rows=int(r.header),column_names=KCOLS),
                    convert_options=pc.ConvertOptions(include_columns=NEEDED,column_types={k:pa.float64() for k in NEEDED}))
    ts,h,l,v,q,a,b=[raw[k].to_numpy() for k in NEEDED]
    avg=np.divide(q,v,out=np.full(len(v),np.nan),where=v>0)
    invalid=(avg>h*1.0001)|(avg<l*.9999)|((v<=0)&(q>0))
    taker=(a>v+1e-6)|(b>q+1e-6)
    return [dict(sym=r.sym,month=r.month,open_time=int(ts[i]),bad_vwap=bool(invalid[i]),bad_taker=bool(taker[i]),
                 low=l[i],high=h[i],vwap=avg[i],volume=v[i],quote=q[i],taker_volume=a[i],taker_quote=b[i])
            for i in np.flatnonzero(invalid|taker)]


def read_daily(s,d,unit):
    name=f'{s}-{unit}-{d}.zip'
    p=SOURCE/name
    if not p.exists():
        body=fetch.get(fetch.BASE+f'data/futures/um/daily/klines/{s}/{unit}/{name}')
        if not body:
            return None,'404'
        p.write_bytes(body)
    body=p.read_bytes()
    with zipfile.ZipFile(io.BytesIO(body)) as ar:
        assert ar.namelist()==[name[:-4]+'.csv']
        raw=ar.read(ar.namelist()[0])
    h=int(not raw.split(b',',1)[0].decode('utf-8-sig').isdigit())
    data=pd.read_csv(io.BytesIO(raw),skiprows=h,names=KCOLS)
    assert not data.open_time.duplicated().any()
    return data,sha256(body).hexdigest()


def example(r):
    d=pd.Timestamp(r.open_time,unit='ms',tz='UTC').date().isoformat()
    rec=dict(sym=r.sym,open_time=r.open_time,month_5m_volume=r.volume,month_5m_quote=r.quote)
    for unit in ('5m','1m'):
        df,digest=read_daily(r.sym,d,unit)
        rec[unit+'_sha256']=digest
        if df is not None:
            group=df[(df.open_time>=r.open_time)&(df.open_time<r.open_time+300000)]
            rec[unit+'_rows']=len(group)
            rec[unit+'_volume']=group.volume.sum()
            rec[unit+'_quote']=group.quote_volume.sum()
    return rec


def main(wait):
    SOURCE.mkdir(exist_ok=True)
    out=[]
    limit=time.monotonic()+900
    for m in MONTHS:
        while True:
            inv=pd.read_csv(ROOT/'manifest.csv')
            q=inv[(inv.month==m)&(inv.field=='5m')]
            if len(q):
                break
            if not wait or time.monotonic()>limit:
                raise RuntimeError('Monthly panel incomplete')
            time.sleep(4)
        with ThreadPoolExecutor(3) as pool:
            rows=[x for a in pool.map(inspect,q.itertuples(index=False)) for x in a]
        out.extend(rows)
        print(m,len(rows),flush=True)
        if rows:
            pd.DataFrame(out).to_csv(ROOT/'anomalies.csv',index=False)
            leading=pd.DataFrame(out).sort_values(['month','sym','open_time']).groupby('month').head(3)
            picked=[r for r in out if r['sym']=='ALICEUSDT' and r['month']=='2023-09']
            leading=pd.concat([leading,pd.DataFrame(picked)],ignore_index=True).drop_duplicates(['sym','open_time'])
            with ThreadPoolExecutor(2) as pool:
                checks=list(pool.map(example,leading.itertuples(index=False)))
            pd.DataFrame(checks).to_csv(ROOT/'anomaly_examples.csv',index=False)
    if out:
        print('Total flagged',len(out),pd.DataFrame(out)[['bad_vwap','bad_taker']].sum().to_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    main(p.parse_args().wait)
