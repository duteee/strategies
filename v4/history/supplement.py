"""Public funding settlement responses only for periods with K lines but no funding ZIP."""
import json
import time
from hashlib import sha256
import requests
import pandas as pd
import numpy as np
from catalog import ROOT,write

API='https://fapi.binance.com/fapi/v1/fundingRate'
DIR=ROOT/'api'/'fundingRate'
COLS='sym month rows sha256 status first_ms last_ms same_5m no_mark raw_sha256'


def load(s,m,session):
    start=pd.Timestamp(m+'-01',tz='UTC')
    lo=int(start.timestamp())*1000
    hi=int((start+pd.offsets.MonthBegin()).timestamp())*1000
    file=DIR/f'{s}-{m}.json'
    source=DIR/f'{s}-{m}.response'
    if source.exists():
        b=source.read_bytes()
    else:
        for attempt in range(6):
            time.sleep(.9)
            try:
                r=session.get(API,params=dict(symbol=s,startTime=lo,endTime=hi-1,limit=1000),timeout=(10,24))
                if r.status_code in (429,418):
                    time.sleep(max(30,int(r.headers.get('Retry-After',30))))
                    continue
                if r.status_code==400 and r.json().get('code')==-1121:
                    b=r.content
                    break
                r.raise_for_status()
                b=r.content
                break
            except requests.RequestException:
                if attempt==5:
                    raise
                time.sleep(1+attempt)
        else:
            raise RuntimeError('Funding API unavailable')
        source.write_bytes(b)
    records=json.loads(b)
    status='ok'
    if isinstance(records,dict) and records.get('code')==-1121:
        status='invalid_symbol'
        records=[]
    if not records and status=='ok':
        status='empty'
    assert isinstance(records,list) and len(records)<1000
    stamps=np.array([int(x['fundingTime']) for x in records],dtype='int64')
    assert ((stamps>=lo)&(stamps<hi)).all() and (np.diff(stamps)>=0).all()
    assert all(x['symbol']==s and np.isfinite(float(x['fundingRate'])) for x in records)
    missing_mark=sum(not x.get('markPrice') or float(x.get('markPrice'))<=0 for x in records)
    repeated=len(stamps)-len(np.unique(stamps//300000))
    out=json.dumps(records,ensure_ascii=False,separators=(',',':')).encode()
    if file.exists():
        assert file.read_bytes()==out
    else:
        file.write_bytes(out)
    return (s,m,len(records),sha256(out).hexdigest(),status,
            int(stamps[0]) if len(stamps) else '',int(stamps[-1]) if len(stamps) else '',repeated,
            missing_mark,sha256(b).hexdigest())


def main():
    catalog=pd.read_csv(ROOT/'catalog.csv')
    full=catalog[~catalog[['sym','month']].duplicated(keep=False)]
    need=full[full.field=='5m'].sort_values(['month','sym'])
    DIR.mkdir(parents=True,exist_ok=True)
    rows=[]
    with requests.Session() as session:
        for r in need.itertuples(index=False):
            item=load(r.sym,r.month,session)
            rows.append(item)
            write('api_manifest.csv',COLS,rows)
            print(len(rows),len(need),r.sym,r.month,item[2],item[4],flush=True)


if __name__=='__main__':
    main()
