"""Validate, align and transform one-minute raw data for the preselected event days."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

import december
from sample import HOME, ROOT, EVENTS, DAYS, selected, lookup
from signals import NAMES, N_FIELDS, WINDOW, REF_NAMES, EPOCH_MS, MS
from signals import aggregate, compute, disagreement, locate, validity, wanted

HISTORY_START = (int(np.datetime64('2021-01-01','ms').astype('int64'))-EPOCH_MS)//(5*MS)
FIELDS = ('open_time open high low close volume close_time quote_volume count '
          'taker_buy_volume taker_buy_quote_volume ignore').split()
PRICE_FIELDS = [0,1,2,3,4,5,9,10]
SRC_COLS = [1,2,3,4,5,7,8,9,10]
PROOF = ('sym','t','bar','disagree','minute','reference')
READ = pc.ConvertOptions(
    include_columns=FIELDS[:-1],
    column_types={name: pa.int64() if name.endswith('_time') else pa.float64()
                  for name in FIELDS[:-1]})


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def dump_csv(name, rows, columns=None):
    temp = ROOT/(name+'.tmp')
    with temp.open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(ROOT/name)


def archive(record, file):
    """Read an entire member, checking ZIP CRC, local digest, size and calendar."""
    source=file.read_bytes()
    if hashlib.sha256(source).hexdigest()!=record['sha256'] or len(source)!=int(record['bytes']):
        raise ValueError(f'Changed local archive {file}')
    sym,period=record['sym'],record['period']
    name=f'{sym}-1m-{period}.csv'
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        if z.namelist()!=[name] or hex(z.getinfo(name).CRC)!=record['crc32']:
            raise ValueError(f'Invalid ZIP schema {file}')
        buf=z.read(name)
    header=int(record['header'])
    if header:
        cols=buf.split(b'\n',1)[0].strip().decode('utf8').split(',')
        if cols!=FIELDS: raise ValueError((file,cols))
    elif not buf[:1].isdigit():
        raise ValueError(f'Missing first timestamp {file}')
    table=pc.read_csv(io.BytesIO(buf),read_options=pc.ReadOptions(
        use_threads=False,skip_rows=header,column_names=FIELDS),convert_options=READ)
    if table.num_rows==0: raise ValueError(f'Empty archive {file}')
    times=table[0].to_numpy()
    closes=table[6].to_numpy()
    d=np.datetime64(period)
    start=int(d.astype('datetime64[ms]').astype('int64'))
    unit='M' if len(period)==7 else 'D'
    end=int((d+np.timedelta64(1,unit)).astype('datetime64[ms]').astype('int64'))
    if not (np.all(times>=start) and np.all(times<end) and np.all(times%MS==0)):
        raise ValueError(f'Off-grid or out-of-range archive {file}')
    raw=np.column_stack([table[i].to_numpy() for i in SRC_COLS])
    flags=validity(raw)
    flags['clock']=closes!=times+MS-1
    minute=(times-EPOCH_MS)//MS
    diff=np.diff(minute)
    if (diff<0).any(): raise ValueError(f'Unsorted archive {file}')
    flags['duplicate']=np.r_[False,diff==0] | np.r_[diff==0,False]
    bad=np.logical_or.reduce(list(flags.values()))
    raw[bad]=np.nan
    summary={
        'file':Path(os.path.relpath(file,ROOT)).as_posix(),
        'rows':len(minute),'first_ms':int(times[0]),'last_ms':int(times[-1]),
        'gaps_interior':int(np.maximum(diff-1,0).sum()),'invalid':int(bad.sum()),
        **{k:int(v.sum()) for k,v in flags.items()}
    }
    return minute,raw,summary


def assignments(rows):
    """Map at most two calendar dates to each decision, without taking a previous close."""
    with (ROOT/'mapping.csv').open(encoding='utf8',newline='') as f:
        mapping={(x['sym'],int(x['day'])):x['period'] for x in csv.DictReader(f)}
    users=defaultdict(set)
    used=set()
    for i,(sym,t,_) in enumerate(rows):
        for d in {t//288,(t-2)//288}:
            users[sym,mapping[sym,d]].add(i)
            used.add((sym,d))
    if used!=set(mapping): raise ValueError('Events changed after download plan')
    return {k:np.array(sorted(v),dtype=np.intp) for k,v in users.items()}


def records():
    """During download inspect only rows fully committed to disk."""
    data=(ROOT/'manifest.csv').read_bytes()
    text=data[:data.rfind(b'\n')+1].decode('utf8')
    return {(r['sym'],r['period']):r for r in csv.DictReader(io.StringIO(text))}


def collect(rows,t,watch):
    plan=assignments(rows)
    target=wanted(t)
    cube=np.full((len(rows),WINDOW,N_FIELDS),np.nan)
    seen=np.zeros((len(rows),WINDOW),dtype=bool)
    quality={}
    start=time.monotonic()
    while len(quality)<len(plan):
        metadata=records()
        for k,record in metadata.items():
            if k in quality or k not in plan: continue
            ix=plan[k]
            if record['status']=='missing':
                quality[k]=dict(record,file='',rows=0,used=0,usable=0)
                continue
            if record['status'] not in ('ok','cached'):
                raise RuntimeError(record)
            minute,raw,profile=archive(record,lookup(*k))
            row,j,pos=locate(minute,target[ix])
            i=ix[row]
            if seen[i,j].any(): raise ValueError(f'Overlapping date assignment {k}')
            seen[i,j]=True
            cube[i,j]=raw[pos]
            quality[k]=dict(record,**profile,used=len(i),usable=int(np.isfinite(raw[pos,0]).sum()))
            if len(quality)%500==0:
                print('inspected',len(quality),'of',len(plan),'seconds',round(time.monotonic()-start),flush=True)
        if len(quality)<len(plan):
            if not watch: raise RuntimeError(f'Download incomplete {len(quality)} / {len(plan)}')
            time.sleep(6)
    checked=[quality[k] for k in sorted(plan,key=lambda k:(k[1],k[0]))]
    cols=list(dict.fromkeys(c for r in checked for c in r))
    dump_csv('archive_quality.csv',checked,cols)
    return cube,seen,checked


def prices(symbols,t):
    """Read the eight matching V4 fields at t-2, t-1, t. No post-decision columns."""
    grid=t[:,None]+np.array([-2,-1,0])
    jobs=defaultdict(list)
    for i,sym in enumerate(symbols):
        for j,bar in enumerate(grid[i]):
            jobs[sym,bar<0].append((i,j))
    ref=np.full((len(t),3,len(PRICE_FIELDS)),np.nan)
    for (sym,early),place in jobs.items():
        file=HOME/'v4'/('prices' if early else 'recent')/(sym+'.npy')
        if not file.exists(): continue
        panel=np.load(file,mmap_mode='r',allow_pickle=False)
        i,j=np.array(place).T
        offsets=grid[i,j]-(HISTORY_START if early else 0)
        inside=(offsets>=0)&(offsets<len(panel))
        ref[i[inside],j[inside]]=panel[np.ix_(offsets[inside],PRICE_FIELDS)]
        del panel
    return ref


def audit(symbols,t,cube,refs):
    windows=cube.reshape(len(t),3,5,N_FIELDS)
    good=np.isfinite(windows).all(axis=(2,3))
    i,j=np.where(good)
    values=aggregate(windows[i,j])
    reference=refs[i,j]
    diff=disagreement(values,reference)
    mismatches=diff.any(1)
    problems=[]
    for r in np.flatnonzero(mismatches):
        a,b=i[r],j[r]
        problems.append(dict(
            sym=symbols[a], t=int(t[a]), bar=int(t[a]+b-2),
            disagree=','.join(np.array(REF_NAMES)[diff[r]]),
            minute=','.join(map(str,values[r])),
            reference=','.join(map(str,reference[r]))))
    windows[i[mismatches],j[mismatches]]=np.nan
    stats=[]
    for k,name in enumerate(REF_NAMES):
        matched=np.isfinite(reference[:,k])
        err=np.abs(reference[matched,k]-values[matched,k])
        stats.append(dict(field=name,comparable=int(matched.sum()),missing=int((~matched).sum()),
                          disagree=int(diff[:,k].sum()),max_abs_error=float(err.max(initial=0))))
    return problems,stats


def save(rows,cube,seen,checked,refs):
    syms=[s for s,t,g in rows]
    t=np.array([x for s,x,g in rows],dtype='int64')
    stage=np.array([g for _,_,g in rows],dtype='int8')
    dec=december.apply(syms,t,refs)
    dump_csv('december.csv',dec,'sym date sha256 observations patched missing'.split())
    n_active=np.isfinite(cube).all(2).sum(1)
    problems,checks=audit(syms,t,cube,refs)
    dump_csv('crosscheck.csv',checks)
    dump_csv('disagreements.csv',problems,PROOF)
    count,asof,values=compute(t,cube)
    output=pa.table(dict(sym=pa.array(syms),t=pa.array(t),
                         m_n=pa.array(count),m_asof=pa.array(asof.data,mask=asof.mask),
                         **{k:pa.array(values[:,j]) for j,k in enumerate(NAMES)}))
    dest=ROOT/'features.parquet'
    temp=ROOT/'features.parquet.part'
    pq.write_table(output,temp,compression='zstd')
    temp.replace(dest)
    report=[]
    for g in ['all']+list(np.unique(stage)):
        select=np.ones(len(rows),dtype=bool) if g=='all' else stage==g
        report.append(dict(stage=g,events=int(select.sum()),
                           complete=int(((count==WINDOW)&select).sum()),
                           last_valid=int((~asof.mask&select).sum()),
                           crossing_day=int(((t%288<2)&select).sum()),
                           absent_minute=int((~seen[select]).sum()),
                           inactive_or_invalid=int(seen[select].sum()-n_active[select].sum()),
                           inconsistent=int(n_active[select].sum()-count[select].sum())))
    dump_csv('coverage.csv',report)
    bad=np.flatnonzero(count<WINDOW)
    failure=[dict(sym=syms[i],t=int(t[i]),stage=int(stage[i]),m_n=int(count[i]),
                  missing=int((~seen[i]).sum()),inactive_or_invalid=int(seen[i].sum()-n_active[i]),
                  inconsistent=int(n_active[i]-count[i])) for i in bad]
    dump_csv('incomplete.csv',failure,'sym t stage m_n missing inactive_or_invalid inconsistent'.split())
    summary=dict(events=report[0],archives=len(checked),
                 missing_archives=sum(x['status']=='missing' for x in checked),
                 cached_archives=sum(x['status']=='cached' for x in checked),
                 bytes=sum(int(x['bytes']) for x in checked),
                 raw_rows=sum(x['rows'] for x in checked),
                 bad_windows=len(problems),features=list(NAMES),
                 refs_sha256=hashlib.sha256(refs.astype('<f8').tobytes()).hexdigest(),
                 december_sha256=sha(december.MANIFEST),
                 patched_references=sum(r['patched'] for r in dec),
                 events_sha256=sha(EVENTS),days_sha256=sha(DAYS),output_sha256=sha(dest))
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2),flush=True)


def run(watch):
    hashes=sha(EVENTS),sha(DAYS)
    rows=selected()
    t=np.array([t for s,t,g in rows],dtype='int64')
    cube,seen,checked=collect(rows,t,watch)
    refs=prices([s for s,t,g in rows],t)
    if (sha(EVENTS),sha(DAYS))!=hashes: raise ValueError('Changed source cohort')
    save(rows,cube,seen,checked,refs)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--watch',action='store_true',help='follow a running fetch.py')
    run(args.parse_args().watch)
