"""Scoped downloader for public USD-M daily metrics only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
from hashlib import sha256
import io
import random
import threading
import time
import zipfile

import numpy as np
import pandas as pd
import requests

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
SOURCE=ROOT.parent/'cohort.parquet'
BASE=pd.Timestamp('2024-07-01')
CDN='https://data.binance.vision/data/futures/um/daily/metrics/'
TLS=threading.local()
LOCK=threading.Lock()
START=0.
HISTORY=1+12


def digest(b):
    return sha256(b).hexdigest()


def cohort():
    x=pd.read_parquet(SOURCE,columns=['sym','t'])
    assert not x.duplicated(['sym','t']).any() and x.sym.str.isalnum().all() and x.sym.str.endswith('USDT').all()
    x['day']=x.t//288
    return x


def tasks(x):
    days=x[['sym','day']].drop_duplicates()
    extra=x.loc[x.t%288<HISTORY,['sym','day']].drop_duplicates().copy()
    extra['day']-=1
    z=pd.concat([days,extra]).drop_duplicates().sort_values(['day','sym'])
    assert len(z)<19000
    z['date']=(BASE+pd.to_timedelta(z.day,unit='D')).dt.strftime('%Y-%m-%d')
    return list(z[['sym','date']].itertuples(index=False,name=None))


def path(s,d):
    return RAW/s/(s+'-metrics-'+d+'.zip')


def reserve(delay=0):
    global START
    with LOCK:
        now=time.monotonic()
        slot=max(START,now+delay)
        START=slot+1./60.
    if slot>now:
        time.sleep(slot-now)


def download(job):
    s,d=job
    p=path(s,d)
    if not hasattr(TLS,'session'):
        TLS.session=requests.Session()
    body=p.read_bytes() if p.exists() else None
    for attempt in range(6):
        try:
            if body is None:
                reserve()
                r=TLS.session.get(CDN+s+'/'+p.name,timeout=(8,22))
                if r.status_code==404:
                    return (s,d,0,'404')
                if r.status_code in (418,429):
                    delay=max(30,int(r.headers.get('Retry-After',30)))
                    print('Rate limit, sleeping',delay,flush=True)
                    reserve(delay)
                    continue
                r.raise_for_status()
                body=r.content
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                if len(z.namelist())!=1 or z.testzip() is not None:
                    raise ValueError('Missing or broken member')
            if not p.exists():
                p.with_suffix('.tmp').write_bytes(body)
                p.with_suffix('.tmp').replace(p)
            return (s,d,len(body),digest(body))
        except (requests.RequestException, ValueError, zipfile.BadZipFile) as exc:
            if attempt==5 or p.exists():
                print('Failed',s,d,repr(exc),flush=True)
                return (s,d,0,'error')
            time.sleep(1+attempt+random.random())
            body=None
    return (s,d,0,'error')


def main(workers):
    x=cohort()
    jobs=tasks(x)
    lock=ROOT/'cohort.sha256'
    content=digest(SOURCE.read_bytes())+' cohort.parquet'
    if lock.exists():
        assert lock.read_text(encoding='utf-8').strip()==content
    else:
        lock.write_text(content+'\n',encoding='utf-8')
    print(len(x),'rows',len(jobs),'archive targets',flush=True)
    for s in x.sym.unique():
        (RAW/s).mkdir(parents=True,exist_ok=True)
    rows=[]
    begun=time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for n,item in enumerate(pool.map(download,jobs),1):
            rows.append(item)
            if n%500==0 or n==len(jobs):
                elapsed=time.monotonic()-begun
                print(n,len(jobs),item[1],round(elapsed,1),'seconds',round(n/elapsed,2),'files/sec',
                      'missing',sum(r[3]=='404' for r in rows),'errors',sum(r[3]=='error' for r in rows),flush=True)
                with (ROOT/'manifest.tmp').open('w',encoding='utf-8',newline='') as fp:
                    w=csv.writer(fp)
                    w.writerow(['sym','date','bytes','sha256'])
                    w.writerows(rows)
                (ROOT/'manifest.tmp').replace(ROOT/'manifest.csv')
    assert all(r[3]!='error' for r in rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=12,choices=range(1,17))
    main(p.parse_args().workers)
