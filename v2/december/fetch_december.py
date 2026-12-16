"""Public Binance UM daily five-minute bars and settled funding missing from Qlib."""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import pandas as pd
import numpy as np
import requests

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from ext.fetch import get,BASE

SYMS='MATICUSDT SYRUPUSDT FRONTUSDT USDCUSDT JUPUSDT EOSUSDT ANTHROPICUSDT MDTUSDT HEIUSDT MOVRUSDT'.split()
BEGIN=pd.Timestamp('2026-12-01',tz='UTC')
END=pd.Timestamp('2026-12-14',tz='UTC')
START=int(BEGIN.timestamp())*1000
STOP=int(END.timestamp())*1000
DATES=pd.date_range(BEGIN, END, inclusive='left',freq='D')
API='https://fapi.binance.com/fapi/v1/fundingRate'
COLS='open_time open high low close quote_volume volume'.split()


def save(p,data):
    if p.exists():
        if p.read_bytes()!=data:
            raise ValueError('Frozen file has changed: '+p.name)
    else:
        p.with_suffix('.tmp').write_bytes(data)
        p.with_suffix('.tmp').replace(p)


def one_day(task):
    sym,day=task
    stamp=day.date().isoformat()
    filename=f'{sym}-5m-{stamp}.zip'
    path=ROOT/'raw'/filename
    key=f'data/futures/um/daily/klines/{sym}/5m/{filename}'
    raw=path.read_bytes() if path.exists() else get(BASE+key)
    if not raw:
        return (sym,stamp,0,0,'404',key),None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert z.namelist()==[filename[:-4]+'.csv'] and z.testzip() is None
        df=pd.read_csv(io.BytesIO(z.read(z.namelist()[0])),dtype=str,usecols=COLS)[COLS]
    numeric=df.astype(float)
    ticks=df.open_time.astype('int64').to_numpy()
    assert (ticks%300000==0).all() and (np.diff(ticks)>0).all()
    start=int(day.timestamp())*1000
    assert ticks.min()>=start and ticks.max()<start+86_400_000
    assert np.isfinite(numeric.values).all() and (numeric[COLS[1:5]]>0).all().all()
    assert (numeric.high>=numeric[['open','close']].max(axis=1)).all()
    assert (numeric.low<=numeric[['open','close']].min(axis=1)).all()
    assert (numeric[['quote_volume','volume']]>=0).all().all()
    save(path,raw)
    return (sym,stamp,len(df),len(raw),sha256(raw).hexdigest(),key),df


def funding(sym,session):
    path=ROOT/'raw'/(sym+'.json')
    if path.exists():
        raw=path.read_bytes()
    else:
        for i in range(5):
            time.sleep(.8)
            try:
                r=session.get(API,params={'symbol':sym,'startTime':START,'endTime':STOP-1,'limit':1000},timeout=(8,20))
                if r.status_code in (418,429):
                    time.sleep(max(30,int(r.headers.get('Retry-After',30))))
                    continue
                if r.status_code==400 and r.json().get('code')==-1121:
                    print(sym,'Invalid symbol',flush=True)
                    raw=r.content
                    break
                r.raise_for_status()
                raw=r.content
                break
            except requests.RequestException:
                if i==4:
                    raise
                time.sleep(i+1)
        else:
            raise RuntimeError('Failed to load '+sym)
        save(path,raw)
    data=json.loads(raw)
    status='ok'
    if isinstance(data,dict) and data.get('code')==-1121:
        data=[]
        status='invalid_symbol'
    assert isinstance(data,list) and len(data)<1000
    if not data and status=='ok':
        status='empty'
    assert all(row['symbol']==sym and np.isfinite(float(row['fundingRate'])) for row in data)
    stamps=np.array([int(row['fundingTime']) for row in data],dtype=np.int64)
    assert ((stamps>=START)&(stamps<STOP)).all() and (np.diff(stamps)>=0).all()
    return sym, data, status, sha256(raw).hexdigest()


def main():
    for path in ['bars','funding','raw']:
        (ROOT/path).mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        daily=[pool.submit(one_day,(s,d)) for s in SYMS for d in DATES]
        with requests.Session() as session:
            funds={s:funding(s,session) for s in SYMS}
        raw=[job.result() for job in daily]
    inv=pd.DataFrame([r for r,x in raw],columns='sym day rows bytes sha256 key'.split())
    inv.to_csv(ROOT/'daily.csv',index=False)
    assert len(inv)==len(SYMS)*len(DATES)
    out=[]
    for sym in SYMS:
        files=[x for r,x in raw if r[0]==sym and x is not None]
        bars=pd.concat(files,ignore_index=True) if files else pd.DataFrame(columns=COLS)
        ticks=bars.open_time.astype('int64').to_numpy()
        assert (np.diff(ticks)>0).all()
        barfile=ROOT/'bars'/(sym+'.csv')
        b=bars.to_csv(index=False,lineterminator='\n').encode()
        save(barfile,b)
        live=(bars.quote_volume.astype(float)>0)&(bars.volume.astype(float)>0)
        _,f,status,raw_digest=funds[sym]
        fundfile=ROOT/'funding'/(sym+'.json')
        fb=json.dumps(f,ensure_ascii=False,separators=(',',':')).encode()
        save(fundfile,fb)
        active=ticks[live]
        stamps=np.array([int(row['fundingTime']) for row in f],dtype=np.int64)
        no_bar=sum(ts//300000*300000 not in set(ticks) for ts in stamps)
        out.append(dict(sym=sym,days=len(files),rows=len(bars),missing_bars=13*288-len(bars),active=int(live.sum()),
                        live_from=int(active.min()) if active.size else None,live_to=int(active.max()) if active.size else None,
                        rates=len(f),funding_status=status,without_bar=no_bar,
                        raw_rates_sha256=raw_digest,bars_sha256=sha256(b).hexdigest(),funding_sha256=sha256(fb).hexdigest()))
    table=pd.DataFrame(out).convert_dtypes()
    table.to_csv(ROOT/'manifest.csv',index=False)
    print(table.iloc[:,:10].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
