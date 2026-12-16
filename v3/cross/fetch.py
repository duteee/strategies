"""Bybit public, unsigned 5m linear perpetual pages on preselected UTC ranges."""
import concurrent.futures as futures
import gzip,hashlib,json,os,threading,time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE=Path(__file__).resolve().parent
COHORT=HERE.parent/'cohort.parquet'
CACHE=HERE/'raw'
EPOCH=1719792000000
STEP=300000
STARTCASE= (pd.Timestamp('2026-11-28',tz='UTC').value//10**6-EPOCH)//STEP
ENDCASE=(pd.Timestamp('2026-12-14',tz='UTC').value//10**6-EPOCH)//STEP
URL='https://api.bybit.com/v5/market/kline'
META='https://api.bybit.com/v5/market/instruments-info?category=linear&limit=1000'
RATE=17
LOCAL=threading.local()
GUARD=threading.Lock()
next_request=0.
stop=threading.Event()


def limit():
    global next_request
    with GUARD:
        now=time.monotonic()
        if now<next_request:
            time.sleep(next_request-now)
        next_request=time.monotonic()+1/RATE


def windows(x):
    jobs=[]
    for sym,g in x.groupby('sym'):
        tt=np.sort(g.t.to_numpy(dtype='int64'))
        if sym=='FIGHTUSDT':
            tt=np.arange(STARTCASE,ENDCASE+1,dtype='int64')
        i=0
        while i<len(tt):
            a=max(0,int(tt[i])-289)
            j=tt.searchsorted(a+1000,side='right')
            b=int(tt[j-1])
            assert b-a<=1000 and b>a
            jobs.append((sym,a,b))
            i=j
    # Stable order. Case first, followed by chronological coverage across all names.
    return sorted(jobs,key=lambda x:(x[0]!='FIGHTUSDT',x[1],x[0]))


def params(sym,a,b):
    return dict(category='linear',symbol=sym,interval=5,limit=1000,start=EPOCH+a*STEP,end=EPOCH+b*STEP-1)


def page(job):
    sym,a,b=job
    path=CACHE/f'{sym}_{a}_{b}.json.gz'
    if not hasattr(LOCAL,'http'):
        LOCAL.http=requests.Session()
    for trial in range(5):
        if stop.is_set(): raise RuntimeError('rate gate closed')
        try:
            if path.is_file():
                raw=gzip.decompress(path.read_bytes())
            else:
                limit()
                if stop.is_set(): raise RuntimeError('rate gate closed')
                r=LOCAL.http.get(URL,params=params(sym,a,b),timeout=(5,15))
                if r.status_code==403:
                    stop.set()
                    raise RuntimeError('Bybit HTTP 403, stop')
                if r.status_code==429:
                    time.sleep(12)
                r.raise_for_status()
                raw=r.content
            z=json.loads(raw)
            code=int(z['retCode'])
            if code==10006:
                time.sleep(8)
                raise ValueError('rate limited')
            if code==10001 and 'symbol is invalid' in z.get('retMsg','').lower():
                n=0
            else:
                if code!=0: raise ValueError(str((code,z.get('retMsg'))))
                result=z['result']
                assert result['category']=='linear' and result['symbol']==sym
                rows=result['list']
                n=len(rows)
                if n:
                    stamp=[int(r[0]) for r in rows]
                    assert len(stamp)==len(set(stamp)) and stamp==sorted(stamp,reverse=True)
                    assert min(stamp)>=EPOCH+a*STEP and max(stamp)<EPOCH+b*STEP
                    assert all(t%STEP==0 for t in stamp) and int(z['time'])>=stamp[0]+STEP
            if not path.is_file():
                tmp=path.with_suffix('.part')
                tmp.write_bytes(gzip.compress(raw,compresslevel=1,mtime=0))
                tmp.replace(path)
            return (sym,a,b,code,n,hashlib.sha256(raw).hexdigest(),int(z['time']),"")
        except (requests.RequestException,KeyError,ValueError,AssertionError) as problem:
            if trial==4: return (sym,a,b,-1,0,'',0,str(problem) or 'invalid response')
            time.sleep(1+trial**2)
    raise RuntimeError('retry loop')


def main():
    CACHE.mkdir(exist_ok=True)
    if not (HERE/'instruments.json').exists():
        raw=requests.get(META,timeout=(6,20))
        raw.raise_for_status()
        assert raw.json()['retCode']==0 and raw.json()['result']['nextPageCursor']==''
        (HERE/'instruments.json').write_bytes(raw.content)
    jobs=windows(pd.read_parquet(COHORT,columns=['sym','t']))
    pd.DataFrame(jobs,columns=['sym','start','stop']).to_csv(HERE/'requests.csv',index=False)
    print('jobs',len(jobs),sum(j[0]=='FIGHTUSDT' for j in jobs),'case',flush=True)
    data=[]
    begin=time.monotonic()
    with futures.ThreadPoolExecutor(max_workers=22) as p:
        fs=[p.submit(page,j) for j in jobs]
        for f in futures.as_completed(fs):
            data.append(f.result())
            if len(data)%200==0 or len(data)==len(jobs):
                elapsed=time.monotonic()-begin
                print(f'done={len(data)}/{len(jobs)}, seconds={elapsed:.1f}, bars={sum(j[4] for j in data)}, errors={sum(j[3]==-1 for j in data)}',flush=True)
                m=pd.DataFrame(data,columns=['sym','start','stop','code','n','sha256','server_ms','issue'])
                m.sort_values(['sym','start']).to_csv(HERE/'manifest.csv',index=False)
    if (m.code==-1).any():
        raise RuntimeError('unresolved pages, rerun same script')

if __name__=='__main__':main()
