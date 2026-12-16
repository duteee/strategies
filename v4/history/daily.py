"""Use only timestamps absent in monthly K lines and explicitly published in the daily archive."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io,zipfile
import pandas as pd
import numpy as np
from catalog import ROOT,MONTHS,write,fetch
from download import filepath
from quality import FIVEM
import argparse

DAILY=ROOT/'daily'
COLUMNS='sym date month bytes sha256 status header rows missing_requested matched'
DAY=24*60*60*1000


def source():
    q=pd.read_csv(ROOT/'quality.csv')
    m=pd.read_csv(ROOT/'manifest.csv')
    headers=m[m.field=='5m'].set_index(['sym','month']).header
    gaps=defaultdict(set)
    def add(s,start,end):
        assert end%FIVEM==0 and start%FIVEM==0
        for ts in range(start,end,FIVEM):
            key=(s,pd.Timestamp(ts,unit='ms',tz='UTC').date().isoformat())
            if (s,key[1][:7]) in headers.index:
                gaps[key].add(ts)
    last={}
    for r in q.loc[~q.no_bars].sort_values(['sym','month']).itertuples(index=False):
        if r.sym in last:
            prev=last[r.sym]
            assert prev<int(r.bar_first)
            if prev+FIVEM!=r.bar_first:
                add(r.sym,prev+FIVEM,int(r.bar_first))
        last[r.sym]=int(r.bar_last)
        if r.holes>0:
            with_header=int(headers.loc[(r.sym,r.month)])
            x=pd.read_csv(filepath(r.sym,r.month,'5m'),usecols=[0],header=0 if with_header else None)
            t=x.iloc[:,0].to_numpy(dtype='int64')
            for k in np.flatnonzero(np.diff(t)>FIVEM):
                add(r.sym,int(t[k])+FIVEM,int(t[k+1]))
    return gaps


def obtain(pair):
    (s,d),need=pair
    file=DAILY/f'{s}-{d}.zip'
    key=f'data/futures/um/daily/klines/{s}/5m/{s}-5m-{d}.zip'
    b=file.read_bytes() if file.exists() else fetch.get(fetch.BASE+key)
    if not b:
        return s,d,d[:7],0,'404','404',-1,0,len(need),0
    with zipfile.ZipFile(io.BytesIO(b)) as ar:
        assert ar.namelist()==[key.split('/')[-1][:-4]+'.csv']
        text=ar.read(ar.namelist()[0])
        h=int(not text.split(b',',1)[0].decode('utf-8-sig').isdigit())
        a=pd.read_csv(io.BytesIO(text),header=0 if h else None)
    assert len(a.columns)==12
    data=a.to_numpy(dtype='float64')
    open_ms=data[:,0].astype('int64')
    begin=int(pd.Timestamp(d,tz='UTC').timestamp())*1000
    assert (open_ms%FIVEM==0).all() and (np.diff(open_ms)>0).all()
    assert open_ms.min()>=begin and open_ms.max()<begin+DAY
    assert np.isfinite(data).all() and (data[:,1:5]>0).all()
    assert (data[:,2]>=np.maximum(data[:,1],data[:,4])).all()
    assert (data[:,3]<=np.minimum(data[:,1],data[:,4])).all()
    assert (data[:,[5,7,8,9,10]]>=0).all()
    assert (data[:,6]-data[:,0]==FIVEM-1).all()
    n=len(set(open_ms).intersection(need))
    if not file.exists():
        file.with_suffix('.part').write_bytes(b)
        file.with_suffix('.part').replace(file)
    return s,d,d[:7],len(b),sha256(b).hexdigest(),'ok',h,len(a),len(need),n


def main(workers):
    DAILY.mkdir(exist_ok=True)
    goals=source()
    jobs=sorted(goals.items(),key=lambda item:(item[0][1],item[0][0]))
    print('Missing',len(jobs),'daily files',sum(len(v) for v in goals.values()),'bars',flush=True)
    rows=[]
    with ThreadPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(obtain,jobs),1):
            rows.append(row)
            if i%50==0 or i==len(jobs):
                print(i,'of',len(jobs),'through',row[1],sum(r[9] for r in rows),'matched',flush=True)
    write('daily_manifest.csv',COLUMNS,rows)
    print('Unresolved',sum(r[8]-r[9] for r in rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    main(p.parse_args().workers)
