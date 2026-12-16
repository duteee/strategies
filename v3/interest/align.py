"""Align scoping keys to strictly lagged Binance daily metrics; no labels, returns or price files."""
from __future__ import annotations
import argparse
import io
import json
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from download import ROOT, SOURCE, BASE, path, digest, cohort, tasks

RAW_FIELDS = ['sum_open_interest','sum_open_interest_value','count_toptrader_long_short_ratio',
              'sum_toptrader_long_short_ratio','count_long_short_ratio','sum_taker_long_short_vol_ratio']
FIELDS = ['oi','oi_value','top_acc','top_pos','all_acc','taker_ratio']
CHANGE = ['oi','top_pos','top_acc','all_acc']
LAGS = {'15m':3,'1h':12,'4h':48}
TAGS = ('init','train','valid','test','case')
SCHEMA = {'create_time':pa.timestamp('s'),'symbol':pa.string(),**{k:pa.float64() for k in RAW_FIELDS}}
BASE_SECONDS = int(BASE.tz_localize('UTC').timestamp())
READ = pacsv.ReadOptions(use_threads=False)
CONVERT = pacsv.ConvertOptions(column_types=SCHEMA,include_columns=list(SCHEMA),
                              null_values=['','null','NULL','NaN','nan','None','N/A','na','-'])
FIGHT='FIGHTUSDT'


def convert(sym,d,b):
    """Use exact five-minute times. Unsorted input is normal. Conflicting duplicates are unavailable."""
    a=np.full((288,len(FIELDS)),np.nan,dtype=np.float64)
    present=np.zeros(288,dtype=bool)
    q=dict(sym=sym,date=d,rows=0,missing_zip=b is None,off_grid=0,wrong_symbol=0,
           reordered=False,duplicates=0,conflict=0,negative_or_infinite=0)
    if b is None:
        return a,present,q
    with zipfile.ZipFile(io.BytesIO(b)) as ar:
        assert ar.namelist()==[f'{sym}-metrics-{d}.csv'],(sym,d,ar.namelist())
        raw=ar.read(ar.namelist()[0])
    table=pacsv.read_csv(io.BytesIO(raw),read_options=READ,convert_options=CONVERT)
    q['rows']=len(table)
    if not len(table):
        return a,present,q
    clocks=table['create_time'].to_numpy().astype('datetime64[s]')
    delta=(clocks-np.datetime64(d,'s')).astype('timedelta64[s]').astype('int64')
    valid=(delta>=0)&(delta<86400)&(delta%300==0)
    q['off_grid']=int((~valid).sum())
    right_sym=table['symbol'].to_numpy()==sym
    q['wrong_symbol']=int((~right_sym).sum())
    valid &= right_sym
    idx=(delta[valid]//300).astype(int)
    q['reordered']=bool((np.diff(idx)<0).any())
    vals=np.column_stack([table[k].to_numpy()[valid] for k in RAW_FIELDS])
    bad=np.isinf(vals)|(vals<0)
    q['negative_or_infinite']=int(bad.sum())
    vals[bad]=np.nan
    a[idx]=vals
    present[idx]=True
    dupes=np.bincount(idx,minlength=288)
    q['duplicates']=int(np.maximum(dupes-1,0).sum())
    for k in np.flatnonzero(dupes>1):
        if any(not np.array_equal(row,a[k],equal_nan=True) for row in vals[idx==k]):
            q['conflict']+=1
            a[k]=np.nan
            present[k]=False
    return a,present,q


def unpack(row):
    s,d=row.sym,row.date
    if row.sha256=='404':
        return convert(s,d,None)
    b=path(s,d).read_bytes()
    if len(b)!=row.bytes or digest(b)!=row.sha256:
        raise ValueError('Changed archive '+s+' '+d)
    return convert(s,d,b)


def expose(x,arrays,observed,idx):
    """idx is the source timestamp t-1 for each row. Each horizon uses exact endpoints only."""
    t=x.t.to_numpy(dtype=np.int64)
    seen=observed[idx]
    ticks=t-1
    stamp=(BASE_SECONDS+ticks*300).astype('datetime64[s]')
    stamp[~seen]=np.datetime64('NaT','s')
    out={'sym':x.sym.values,'t':t,'oi_time':stamp,'oi_tick':pd.array(np.where(seen,ticks,np.nan),dtype='Int64'),
         'oi_age':np.where(seen,2.,np.nan).astype('float32')}
    for j,key in enumerate(FIELDS):
        values=arrays[idx,j]
        out[key]=values
        if key in CHANGE:
            for suffix,n in LAGS.items():
                prev=arrays[idx-n,j]
                change=np.divide(values,prev,out=np.full(len(values),np.nan),where=prev>0)-1
                out[key+'_'+suffix]=change
    return pd.DataFrame(out)


def schedule(x,jobs):
    # An optional previous day for 4h is used only if it also appears in the frozen job set.
    pairs=x[['sym','day']].drop_duplicates()
    used=set(pairs.itertuples(index=False,name=None))
    used |= {(s,d-1) for s,d in used}
    return [(s,d) for s,d in jobs if (s,(pd.Timestamp(d)-BASE).days) in used]


def build(tag,x,required,manifest):
    chosen=pd.MultiIndex.from_tuples(required,names=['sym','date'])
    sub=manifest.set_index(['sym','date']).loc[chosen].reset_index()
    days=((pd.to_datetime(sub.date)-BASE).dt.days).astype('int64')
    all_days=pd.MultiIndex.from_arrays([sub.sym,days],names=['sym','day'])
    want=pd.MultiIndex.from_frame(x[['sym','day']])
    mapping=all_days.get_indexer(want)
    assert (mapping>=0).all()
    # Use a 49-slot previous-day prefix in each specific day, never the preceding ticker's history.
    width=288+49
    panel=np.full((len(sub),width,len(FIELDS)),np.nan)
    seen=np.zeros((len(sub),width),dtype=bool)
    quality=[]
    for i,r in enumerate(sub.itertuples(index=False)):
        vals,present,q=unpack(r)
        panel[i,49:]=vals
        seen[i,49:]=present
        q['observed']=int(present.sum())
        for j,key in enumerate(FIELDS):
            q[key]=int(np.isfinite(vals[:,j]).sum())
        quality.append(q)
    previous=all_days.get_indexer(pd.MultiIndex.from_arrays([sub.sym,days-1]))
    ok=np.flatnonzero(previous>=0)
    panel[ok,:49]=panel[previous[ok],-49:]
    seen[ok,:49]=seen[previous[ok],-49:]
    index=mapping*width+48+x.t.to_numpy()%288
    result=expose(x,panel.reshape(-1,len(FIELDS)),seen.ravel(),index)
    assert len(result)==len(x) and not result.duplicated(['sym','t']).any()
    assert (result.sym.eq(FIGHT)==(tag=='case')).all()
    for c in result:
        if c not in ('sym','oi_tick','oi_time'):
            assert not np.isinf(result[c]).any()
    pd.DataFrame(quality).to_csv(ROOT/(tag+'_quality.csv'),index=False)
    temp=ROOT/(tag+'.part')
    result.to_parquet(temp,compression='zstd',index=False)
    temp.replace(ROOT/(tag+'.parquet'))
    print(tag,'aligned',len(result),'timestamps',result.oi_tick.notna().sum(),'oi',result.oi.notna().sum(),flush=True)


def keys():
    assert (ROOT/'cohort.sha256').read_text(encoding='utf-8').split()[0]==digest(SOURCE.read_bytes())
    x=cohort()
    x['tag']=pd.read_parquet(SOURCE,columns=['tag']).tag.to_numpy()
    assert set(x.tag)==set(TAGS) and (x.sym.eq(FIGHT)==x.tag.eq('case')).all()
    return x


def execute(wait=False):
    x=keys()
    jobs=tasks(x)
    for tag in TAGS:
        part=x[x.tag==tag].copy()
        needed=schedule(part,jobs)
        deadline=time.monotonic()+1200
        while True:
            source=pd.read_csv(ROOT/'manifest.csv',dtype={'sha256':str})
            available=set(zip(source.sym,source.date))
            if set(needed)<=available:
                break
            if not wait or time.monotonic()>deadline:
                raise ValueError(f'Incomplete manifest for {tag}')
            time.sleep(3)
        build(tag,part,needed,source)
    result=pd.concat([pd.read_parquet(ROOT/(tag+'.parquet')) for tag in TAGS],ignore_index=True)
    assert len(result)==len(x)
    sort=pd.MultiIndex.from_frame(result[['sym','t']]).get_indexer(pd.MultiIndex.from_frame(x[['sym','t']]))
    assert (sort>=0).all()
    result=result.iloc[sort].reset_index(drop=True)
    assert result.sym.equals(x.sym.reset_index(drop=True)) and result.t.equals(x.t.reset_index(drop=True))
    result.to_parquet(ROOT/'aligned.tmp',compression='zstd',index=False)
    (ROOT/'aligned.tmp').replace(ROOT/'aligned.parquet')
    qc=pd.concat([pd.read_csv(ROOT/(tag+'_quality.csv')) for tag in TAGS]).drop_duplicates()
    assert not qc.duplicated(['sym','date']).any() and len(qc)==len(jobs)
    qc.sort_values(['date','sym']).to_csv(ROOT/'quality.csv',index=False)
    cover=result.drop(columns=['t','sym']).notna().groupby(x.tag.to_numpy()).sum()
    cover.insert(0,'total',x.groupby('tag').size())
    cover.to_csv(ROOT/'coverage.csv',index_label='tag')
    print('complete',len(result),len(qc),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    execute(p.parse_args().wait)
