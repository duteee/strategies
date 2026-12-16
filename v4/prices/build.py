"""Build causal UTC USDT perpetual panels in the v2 column order, plus two raw fields."""
from collections import defaultdict, namedtuple
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import io
import json
import os
import re
import runpy
import sys
import time
import zipfile

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.csv as pc

ROOT=Path(__file__).resolve().parent
V2=ROOT.parents[1]/'v2'
HISTORY=ROOT.parent/'history'
EXCLUSIONS=V2/'ext'/'exclusions.py'
EXCLUDE=runpy.run_path(str(EXCLUSIONS))['EXCLUDE']
STEP=300000
KLINE='open_time open high low close volume close_time quote_volume count taker_buy_volume taker_buy_quote_volume ignore'.split()
FUND='calc_time funding_interval_hours last_funding_rate'.split()
QUALITY='sym first last liquid gaps rates bad_vwap compared mismatch qlib public_fill sha256'.split()
DETAILS='sym supplied first_bar last_bar zero_quote rates_without_mark duplicates_collapsed count_precision_loss bad_taker zero_count_traded'.split()
MONTHLY=('sym month has_price_archive has_rate_archive rows liquid zero_quote bar_gaps '
         'funding_messages funding_rates rates_without_mark duplicates_collapsed bad_vwap').split()
FIELDS=['sym','month','field','bytes','sha256','status','header']
Source=namedtuple('Source',FIELDS)
O,H,L,C,Q,VW,LATE,RATE,MARK,TAKER,COUNT=range(11)
pa.set_memory_pool(pa.system_memory_pool())
pa.set_cpu_count(1)
PROCESS=psutil.Process()


def ms(month):
    return int(datetime.strptime(month,'%Y-%m').replace(tzinfo=timezone.utc).timestamp())*1000


def following(month):
    y,m=map(int,month.split('-'))
    return f'{y+int(m==12):04d}-{m%12+1:02d}'


BASE=ms('2021-01')
STOP=ms('2024-07')
SIZE=(STOP-BASE)//STEP
assert SIZE==367776


def usage():
    m=PROCESS.memory_info()
    return int(getattr(m,'peak_wset',m.rss))


def digest(path):
    with path.open('rb') as f:
        h=sha256()
        for data in iter(lambda:f.read(1024*1024),b''):
            h.update(data)
        return h.hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def save_table(name,fields,records):
    dst=ROOT/name
    tmp=dst.with_suffix('.part')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields)
        w.writerows(records)
    tmp.replace(dst)


def source_list(mode):
    reference=mode=='reference'
    root=V2/'ext' if reference else HISTORY
    manifest=root/'manifest.csv'
    items=[]
    seen=set()
    for d in rows(manifest):
        if reference and not '2024-07'<=d['month']<'2025-01':
            continue
        item=Source(*(d.get(k,'') for k in FIELDS))
        key=item[:3]
        if key in seen or not re.fullmatch('[A-Z0-9]+USDT',item.sym):
            raise ValueError(f'Duplicate or invalid source {key}')
        if item.status!='ok' or int(item.bytes)<=0 or not re.fullmatch('[0-9a-f]{64}',item.sha256):
            raise ValueError(f'Unverified archive {key}')
        assert item.field in ('5m','fundingRate')
        items.append(item)
        seen.add(key)
    if not reference:
        catalog={tuple(v[k] for k in FIELDS[:3]):int(v['size']) for v in rows(HISTORY/'catalog.csv')}
        assert catalog and len(seen)>0 and all('2021-01'<=x.month<'2024-07' for x in items)
        if mode=='build' and seen!=set(catalog):
            raise ValueError(f'Archive download incomplete, {len(seen)} observed vs {len(catalog)} expected')
        if mode=='preview':
            last=max(x.month for x in items)
            assert seen=={k for k in catalog if k[1]<=last},'Partial month'
        assert all(catalog[x[:3]]==int(x.bytes) for x in items)
    group=defaultdict(list)
    for source in items:
        if source.sym not in EXCLUDE:
            group[source.sym].append(source)
    assert group
    return group,items,root if reference else root/'raw'


def classify_timestamps(x):
    """Return integer UTC milliseconds without rounding into a later interval."""
    x=np.asarray(x,dtype=np.int64)
    if not len(x): return x
    lo,hi=int(x.min()),int(x.max())
    for a,b,num,den in [(10**9,10**10,1000,1),(10**12,10**13,1,1),
                        (10**15,10**16,1,1000),(10**18,10**19,1,10**6)]:
        if a<=lo and hi<b:
            return x*num//den
    raise ValueError(f'Ambiguous timestamp scale {lo} .. {hi}')


def parse_csv(raw,field,expected_header=''):
    cols=KLINE if field=='5m' else FUND
    first=raw.partition(b'\n')[0].decode('utf-8-sig').strip().split(',')
    header=int(not first[0].isdigit())
    if len(first)!=len(cols) or (header and first!=cols):
        raise ValueError(f'Unexpected {field} schema {first}')
    if expected_header!='' and int(expected_header)!=header:
        raise ValueError('Archive header differs from manifest')
    times={'open_time','close_time','calc_time','count'}
    fields={k:(pa.int64() if k in times else pa.float64()) for k in cols}
    table=pc.read_csv(pa.BufferReader(raw),
        read_options=pc.ReadOptions(column_names=cols,skip_rows=header,use_threads=False,block_size=2**21),
        convert_options=pc.ConvertOptions(column_types=fields))
    assert table.num_columns==len(cols) and table.num_rows>0
    assert not any(a.null_count for a in table.columns)
    return {k:v.to_numpy(zero_copy_only=False) for k,v in zip(cols,table.columns)}


def source_table(source,path):
    p=path/source.field/(source.sym+'-'+source.month+'.zip')
    return read_zip(source,p)


def read_zip(source,p):
    body=p.read_bytes()
    if len(body)!=int(source.bytes) or sha256(body).hexdigest()!=source.sha256:
        raise ValueError(f'Archive hash or length changed {p}')
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        name=f'{source.sym}-{source.field}-{source.month}.csv'
        if z.namelist()!=[name]:
            raise ValueError(f'Unexpected ZIP member {p} {z.namelist()}')
        raw=z.read(name)
    return parse_csv(raw,source.field,source.header)


def settle(bins,values):
    """Match v2: one nonzero is allowed in a bin, any additional nonzero is ambiguous."""
    bins=np.asarray(bins,dtype=np.int64)
    values=np.asarray(values,dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Invalid rate')
    uni,ind=np.unique(bins,return_inverse=True)
    if len(uni)==len(bins):
        return bins,values
    if np.bincount(ind,weights=(values!=0)).max()>1:
        raise ValueError('Multiple nonzero settlements in the same five-minute interval')
    return uni,np.bincount(ind,weights=values)


def place(a,month,kind,z,origin):
    key='open_time' if kind=='5m' else 'calc_time'
    stamp=classify_timestamps(z[key])
    if not (len(stamp) and (stamp>=ms(month)).all() and (stamp<ms(following(month))).all()):
        raise ValueError(f'Out-of-month {key} in {month}')
    ix=(stamp-origin)//STEP
    if ix.min()<0 or ix.max()>=len(a):
        raise ValueError('Observation outside the requested UTC panel')
    if kind=='fundingRate':
        k,values=settle(ix,z['last_funding_rate'])
        if np.isfinite(a[k,RATE]).any():
            raise ValueError('Settlement bin was already populated')
        a[k,RATE]=values
        return len(stamp)-len(k)
    if (stamp%STEP!=0).any() or np.any(np.diff(stamp)<=0) or np.isfinite(a[ix,O]).any():
        raise ValueError('K-line observations are duplicated, unordered or off-grid')
    end=classify_timestamps(z['close_time'])
    if not (end==stamp+STEP-1).all():
        raise ValueError('Unexpected K-line closing time')
    op,h,l,c,q,v,taker,n=(z[col] for col in ('open','high','low','close','quote_volume','volume','taker_buy_quote_volume','count'))
    if not (np.isfinite(op+h+l+c+q+v+taker).all() and (l>0).all() and
        (h>=np.maximum(op,c)).all() and (l<=np.minimum(op,c)).all() and
        (q>=0).all() and (v>=0).all() and (taker>=0).all() and (n>=0).all()):
        raise ValueError('Negative volume or invalid price envelope')
    vw=np.divide(q,v,out=np.full(len(v),np.nan),where=v>0)
    a[ix,:6]=np.column_stack((op,h,l,c,q,vw))
    a[ix,TAKER]=taker
    a[ix,COUNT]=n
    if not np.array_equal(a[ix,COUNT].astype('int64'),n):
        raise ValueError('A reported trade count cannot be represented exactly in float32')
    return 0


def finalize(a):
    """v2 uses the contemporaneous perpetual open as a settlement proxy on ZIP-only intervals."""
    paid=np.flatnonzero(np.isfinite(a[:,RATE]))
    a[paid,MARK]=a[paid,O]
    liquid=np.flatnonzero(np.isfinite(a[:,C])&(a[:,Q]>0))
    bad=(a[:,VW]>a[:,H]*1.0001)|(a[:,VW]<a[:,L]*.9999)
    a[bad,VW]=np.nan
    # Quarantine volume-derived features on the same bars, preserving raw OHLC and Q.
    a[bad,TAKER:COUNT+1]=np.nan
    assert np.isnan(a[:,LATE]).all()
    return liquid,paid,bad


def daily_sources(group):
    out=defaultdict(dict)
    keys={(s,x.month) for s,f in group.items() for x in f if x.field=='5m'}
    for r in rows(HISTORY/'daily_manifest.csv'):
        s,d=r['sym'],r['date']
        if s in EXCLUDE:
            continue
        assert (s,r['month']) in keys and r['month']==d[:7] and d not in out[s]
        assert r['status'] in ('404','ok') and (r['status']=='ok')==(int(r['bytes'])>0)
        assert 0<=int(r['matched'])<=int(r['missing_requested'])<=288
        out[s][d]=r
    return out


DAILY=('daily_requests daily_archives daily_overlaps daily_filled daily_unresolved').split()


def fill_days(a,origin,sym,stats,requests):
    """Prove the daily inventory covers every internal missing slot in an existing K-line month."""
    idx=np.flatnonzero(np.isfinite(a[:,O]))
    needs={}
    if len(idx):
        for day in np.unique((np.flatnonzero(~np.isfinite(a[idx[0]:idx[-1]+1,O]))+idx[0])//288):
            first=int(day)*288
            date=datetime.fromtimestamp((origin+first*STEP)/1000,timezone.utc).date().isoformat()
            if '5m' in stats.get(date[:7],{}):
                needs[date]=first
    if set(needs)!=set(requests):
        missing=set(needs)-set(requests)
        excess=set(requests)-set(needs)
        raise ValueError(f'Daily archive inventory incomplete for {sym}, missing {sorted(missing)} excess {sorted(excess)}')
    for date,first in needs.items():
        r=requests[date]
        rec=stats[date[:7]]
        now=a[first:first+288]
        src=np.full_like(now,np.nan)
        slots=np.arange(first,first+288)
        need=np.isnan(now[:,O]) & (slots>=idx[0]) & (slots<=idx[-1])
        assert int(need.sum())==int(r['missing_requested'])
        if r['status']=='ok':
            source=Source(sym,date,'5m',r['bytes'],r['sha256'],'ok',r['header'])
            z=read_zip(source,HISTORY/'daily'/f'{sym}-{date}.zip')
            assert len(z['open_time'])==int(r['rows'])
            place(src,date[:7],'5m',z,origin+first*STEP)
        overlap=np.isfinite(now[:,O]) & np.isfinite(src[:,O])
        cols=[O,H,L,C,Q,VW,TAKER,COUNT]
        if not np.array_equal(now[overlap][:,cols],src[overlap][:,cols],equal_nan=True):
            raise ValueError(f'Monthly/daily value conflict for {sym} {date}')
        fill=need & np.isfinite(src[:,O])
        matched=int(fill.sum())
        assert matched==int(r['matched'])
        rows_to_fill=np.flatnonzero(fill)
        now[np.ix_(rows_to_fill,cols)]=src[np.ix_(rows_to_fill,cols)]
        values=[1,int(r['status']=='ok'),int(overlap.sum()),matched,int(need.sum())-matched]
        for key,n in zip(DAILY,values):
            rec[key]=rec.get(key,0)+n


def supplements(group):
    """Only explicit public funding responses for months without a ZIP."""
    info=HISTORY/'api_manifest.csv'
    api={}
    expected={(s,r.month) for s,l in group.items() for r in l if r.field=='5m'}
    expected-={(s,r.month) for s,l in group.items() for r in l if r.field=='fundingRate'}
    if info.exists():
        for r in rows(info):
            key=r['sym'],r['month']
            if r['sym'] in EXCLUDE:
                continue
            assert key in expected and key not in api,key
            assert r['status'] in ('ok','empty','invalid_symbol'),r
            api[key]=r
    if set(api)!=expected:
        raise ValueError(f'Expected API inventory for {len(expected)} gaps, got {len(api)}')
    return api


def load_api(a,origin,r):
    sym,month=r['sym'],r['month']
    path=HISTORY/'api'/'fundingRate'/f'{sym}-{month}.json'
    body=path.read_bytes()
    if sha256(body).hexdigest()!=r['sha256']:
        raise ValueError(f'API response changed {path}')
    events=json.loads(body)
    assert isinstance(events,list) and len(events)==int(r['rows'])
    assert bool(events)==(r['status']=='ok')
    if not events:
        return 0,0,[]
    assert all(z['symbol']==sym for z in events)
    t=classify_timestamps([int(z['fundingTime']) for z in events])
    assert ((t>=ms(month))&(t<ms(following(month)))).all()
    ix=(t-origin)//STEP
    if ix.min()<0 or ix.max()>=len(a):
        raise ValueError('API response outside the requested UTC panel')
    rates=np.array([float(z['fundingRate']) for z in events])
    bins,values=settle(ix,rates)
    assert not np.isfinite(a[bins,RATE]).any()
    a[bins,RATE]=values
    # On a mixed duplicate bucket take the non-zero settlement's mark.
    chosen=dict(zip(bins,values))
    marks={}
    for i,z,v in zip(ix,events,rates):
        if v==0 and chosen[i]!=0:
            continue
        value=float(z.get('markPrice') or 0)
        if value>0:
            assert np.isfinite(value) and i not in marks
            marks[i]=value
    return len(t),len(ix)-len(bins),list(marks.items())


def month_report(a,origin,sym,months,stats,bad):
    out=[]
    for m in sorted(months):
        rec=stats[m]
        begin=(ms(m)-origin)//STEP
        end=(ms(following(m))-origin)//STEP
        x=a[begin:end]
        marks=np.flatnonzero(np.isfinite(x[:,O]))
        gaps=marks[-1]-marks[0]+1-len(marks) if len(marks) else 0
        rates=np.isfinite(x[:,RATE])
        out.append((sym,m,int('5m' in rec),int('fundingRate' in rec),len(marks),int((x[:,Q]>0).sum()),
                    int((x[:,Q]==0).sum()),int(gaps),rec.get('fundingRate',0)+rec.get('api',0),
                    int(rates.sum()),int((rates & ~np.isfinite(x[:,MARK])).sum()),rec.get('duplicates',0),
                    int(bad[begin:end].sum()),rec.get('api',0),rec.get('api_marks',0),
                    *(rec.get(x,0) for x in DAILY)))
    return out


def convert(sym,sources,root,mode,origin,n,api,daily):
    a=np.full((n,11),np.nan,dtype=np.float32)
    stats=defaultdict(dict)
    for src in sources:
        try:
            z=source_table(src,root)
            dup=place(a,src.month,src.field,z,origin)
        except Exception as e:
            raise ValueError(f'{src.sym} {src.month} {src.field} {e!r}') from e
        rec=stats[src.month]
        rec[src.field]=len(next(iter(z.values())))
        rec['duplicates']=rec.get('duplicates',0)+dup
    if mode=='build':
        fill_days(a,origin,sym,stats,daily.get(sym,{}))
    api_marks=[]
    for m,rec in stats.items():
        supplement=api.get((sym,m))
        if supplement is not None:
            assert 'fundingRate' not in rec and '5m' in rec
            count,dup,marks=load_api(a,origin,supplement)
            rec['api']=count
            rec['api_marks']=len(marks)
            rec['duplicates']+=dup
            api_marks.extend(marks)
    ix,paid,bad=finalize(a)
    for i,v in api_marks:
        a[i,MARK]=v
    monthly=month_report(a,origin,sym,stats.keys(),stats,bad)
    idx=np.flatnonzero(np.isfinite(a[:,O]))
    detail=(sym,len(idx),int(idx[0]) if len(idx) else '',int(idx[-1]) if len(idx) else '',
            int((a[:,Q]==0).sum()),int(np.isnan(a[paid,MARK]).sum()),
            int(sum(x['duplicates'] for x in stats.values())),0,
            int((a[:,TAKER]>a[:,Q]).sum()),int(((a[:,Q]>0)&(a[:,COUNT]==0)).sum()))
    if not len(ix):
        return sym,None,detail,monthly
    checksum=''
    if mode=='build':
        target=ROOT/f'{sym}.npy'
        tmp=ROOT/f'{sym}.npy.part'
        with tmp.open('wb') as f:
            np.save(f,a,allow_pickle=False)
        checksum=digest(tmp)
        if target.exists() and digest(target)!=checksum:
            raise RuntimeError(f'Refuse to replace different existing panel {target}')
        tmp.replace(target)
    elif mode=='reference':
        ref=V2/'data'/'init'/f'{sym}.npy'
        x=np.load(ref,mmap_mode='r',allow_pickle=False)
        assert x.dtype==np.float32 and x.shape==(n,9)
        if not np.array_equal(x,a[:,:9],equal_nan=True):
            different=(x!=a[:,:9])&~(np.isnan(x)&np.isnan(a[:,:9]))
            raise ValueError(f'v2 regression {sym}, columns {different.sum(axis=0)}')
        checksum=digest(ref)
    record=(sym,int(ix[0]),int(ix[-1]),len(ix),int(ix[-1]-ix[0]+1-len(ix)),
            len(paid),int(bad.sum()),0,0,0,0,checksum)
    return sym,record,detail,monthly


def run(mode='build',workers=4):
    if not __debug__:
        raise RuntimeError('Use normal Python with assertions enabled')
    assert 1<=workers<=4
    started=time.monotonic()
    group,items,root=source_list(mode)
    months=sorted({x.month for x in items})
    assert all(following(m)==n for m,n in zip(months[:-1],months[1:]))
    origin=ms(months[0])
    n=(ms(following(months[-1]))-origin)//STEP
    if mode=='build':
        assert origin==BASE and n==SIZE and len(months)==42
    api=supplements(group) if mode=='build' else {}
    daily=daily_sources(group) if mode=='build' else {}
    print(mode,len(months),'months',len(items),'archives',len(group),'candidate symbols',n,'bars',flush=True)
    # One array per worker. The completed tasks only retain small numeric summaries.
    out=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def one(sym):
            return convert(sym,group[sym],root,mode,origin,n,api,daily)
        for j,info in enumerate(pool.map(one,sorted(group)),1):
            out.append(info)
            if j%50==0 or j==len(group):
                print(j,'symbols',round(time.monotonic()-started,2),'seconds','peak',round(usage()/10**6,1),'MB',flush=True)
                if usage()>=10**9:raise MemoryError('Memory threshold reached')
    quality=[r[1] for r in out if r[1] is not None]
    details=[r[2] for r in out]
    discarded=[(r[0],'no_positive_quote' if r[2][1] else 'no_kline_archive') for r in out if r[1] is None]
    monthly=[rec for r in out for rec in r[3]]
    excluded=sorted(set(x.sym for x in items)&EXCLUDE)
    if mode=='reference':
        old=list(rows(V2/'data'/'init'/'quality.csv'))
        assert len(quality)==len(old)
        for now,before in zip(quality,old):
            if tuple(str(value) for value in now)!=tuple(before[k] for k in QUALITY):
                raise ValueError(f'v2 coverage regression {now[0]}')
    result=dict(mode=mode,first=months[0],last=months[-1],steps=n,published=len(quality),
        source_symbols=len(group),skipped=len(discarded),excluded=excluded,archives=len(items),
        rates=sum(x[5] for x in quality),liquid=sum(x[3] for x in quality),bad_vwap=sum(x[6] for x in quality),
        supplied=sum(x[1] for x in details),zero_quote=sum(x[4] for x in details),
        rates_without_mark=sum(x[5] for x in details),duplicates_collapsed=sum(x[6] for x in details),
        bad_taker=sum(x[8] for x in details),zero_count_traded=sum(x[9] for x in details),
        api_gaps_checked=len(api),api_records=sum(x[13] for x in monthly),api_marks=sum(x[14] for x in monthly),
        **{key:sum(x[i] for x in monthly) for i,key in enumerate(DAILY,15)},
        workers=workers,peak_rss_bytes=usage(),seconds=round(time.monotonic()-started,2))
    if mode=='build':
        assert {p.stem for p in ROOT.glob('*.npy')}==set(r[0] for r in quality)
        provenance=[(r.sym,r.month,r.field,r.sha256) for r in items if r.sym not in EXCLUDE]
        provenance.extend((s,m,'api',d['sha256']) for (s,m),d in api.items())
        provenance.extend((s,d,'daily',r['sha256']) for s,g in daily.items() for d,r in g.items() if r['status']=='ok')
        save_table('inputs.csv',['sym','period','source','sha256'],sorted(provenance))
        save_table('details.csv',DETAILS,details)
        save_table('monthly.csv',MONTHLY+['api_messages','api_marks']+DAILY,monthly)
        save_table('skipped.csv',['sym','reason'],discarded+[(s,'v2_exclusion') for s in excluded])
        save_table('quality.csv',QUALITY,quality)
    elif mode=='reference':
        save_table('regression.csv',QUALITY,quality)
    (ROOT/f'{mode}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['reference','preview','build'],default='build')
    ap.add_argument('--workers',type=int,choices=[1,2,3,4],default=4)
    args=ap.parse_args()
    run(args.mode,args.workers)
