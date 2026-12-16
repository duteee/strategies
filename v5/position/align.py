"""Exact pre-signal open-interest snapshots and account/position divergence."""
from collections import Counter, defaultdict
from hashlib import md5
from pathlib import Path
import csv
import io
import json
import time
import zipfile

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.csv as pc

from source import (ROOT, SOURCE, DAYS, V3, CASE, STEP, EPOCH_MS, digest, iso, path,
                    old_manifest, save, save_csv, select, tasks)

INPUTS = ('sum_open_interest', 'sum_open_interest_value', 'count_toptrader_long_short_ratio',
          'sum_toptrader_long_short_ratio', 'count_long_short_ratio', 'sum_taker_long_short_vol_ratio')
NAMES = ('oi', 'value', 'top_acc', 'top_pos', 'all_acc', 'taker')
HEAD = ['create_time','symbol',*INPUTS]
GAPS = {'gap_pos_acc':('top_pos','top_acc'), 'gap_acc_all':('top_acc','all_acc'),
        'gap_pos_all':('top_pos','all_acc')}
PERIODS = (5,15,60)
LAGS = (1,2,4,13)
NULL = -1
COLUMNS = {'create_time':pa.timestamp('ns'),'symbol':pa.string(),**{k:pa.float64() for k in INPUTS}}
READ = pc.ReadOptions(use_threads=False)
CONVERT = pc.ConvertOptions(column_types=COLUMNS, include_columns=HEAD,
                            null_values=['','null','NULL','NaN','nan','None','N/A','na','-'])
pa.set_cpu_count(1)
pa.set_memory_pool(pa.system_memory_pool())


def inventory():
    """Reject an incomplete fetch or a changed sample, manifest, day selection or V3 cache."""
    scope = json.loads((ROOT/'scope.json').read_bytes())
    assert digest(SOURCE.read_bytes()) == scope['events_sha256']
    assert digest(DAYS.read_bytes()) == scope['days_sha256']
    assert all(digest((V3/k).read_bytes()) == v for k,v in scope['v3_manifests'].items())
    x = select()
    goal = tasks(x)
    assert len(x) == scope['rows'] and len(goal) == scope['jobs']
    with (ROOT/'jobs.csv').open(encoding='utf-8',newline='') as f:
        jobs = list(csv.DictReader(f))
    with (ROOT/'manifest.csv').open(encoding='utf-8',newline='') as f:
        manifest = list(csv.DictReader(f))
    with (ROOT/'first.csv').open(encoding='utf-8',newline='') as f:
        first = list(csv.DictReader(f))
    before = {}
    for row in first:
        s = row['sym']
        assert digest((ROOT/'first'/(s+'.xml')).read_bytes()) == row['sha256']
        before[s] = row['first_date']
    assert [(r['sym'],r['date']) for r in jobs] == goal
    assert [(r['sym'],r['date']) for r in manifest] == goal
    assert dict(Counter(r['source'] for r in jobs)) == scope['sources']
    old = old_manifest()
    for r,plan in zip(manifest,jobs,strict=True):
        s,d = r['sym'],r['date']
        source,status = r['source'],r['status']
        assert source == plan['source']
        if (s,d) in old:
            assert status == 'ok' and (source,int(r['bytes']),r['sha256']) == old[s,d]
        elif s in before and (not before[s] or d < before[s]):
            assert status == source == ('before_archive' if before[s] else 'empty_directory')
        else:
            assert source == 'v5' and status in ('ok','404'),r
        if status != 'ok':
            assert not r['sha256'] and int(r['bytes']) == 0
    return x, manifest


def decode(s, day, body):
    """Align only exact same-day UTC observations and invalidate contradictory duplicates."""
    raw = np.full((288,6), np.nan)
    stamp = np.full(288, NULL, dtype='int64')
    q = dict(rows=0, off_grid=0, wrong_symbol=0, reordered=0, duplicates=0, conflicts=0,
             bad_fields=0, zero_oi=0)
    if body is None:
        return raw,stamp,q
    member = f'{s}-metrics-{day}.csv'
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        if z.namelist() != [member] or z.getinfo(member).file_size > 2_000_000:
            raise ValueError((s,day,z.namelist()))
        payload = z.read(member)
    if payload.partition(b'\n')[0].decode('utf-8-sig').strip().split(',') != HEAD:
        raise ValueError((s,day,'unexpected header'))
    table = pc.read_csv(pa.BufferReader(payload),read_options=READ,convert_options=CONVERT)
    q['rows'] = len(table)
    if not len(table):
        return raw,stamp,q
    ns = table['create_time'].to_numpy(zero_copy_only=False).view('int64')
    start = np.datetime64(day,'ns').astype('int64')
    on_clock = (ns >= start) & (ns < start+86400000000000) & (ns % (STEP*1000000) == 0)
    correct = table['symbol'].to_numpy(zero_copy_only=False) == s
    q['off_grid'] = int((~on_clock).sum())
    q['wrong_symbol'] = int((~correct).sum())
    use = on_clock & correct
    when = ns[use]
    slot = (when-start)//(STEP*1000000)
    q['reordered'] = int((np.diff(slot)<0).any())
    vals = np.column_stack([table[k].to_numpy(zero_copy_only=False)[use] for k in INPUTS])
    invalid = np.isinf(vals) | (vals < 0)
    q['bad_fields'] = int(invalid.sum())
    vals[invalid] = np.nan
    q['zero_oi'] = int((vals[:,0]==0).sum())
    raw[slot] = vals
    # Use the actual raw timestamp, never synthesize a timestamp for a missing observation.
    stamp[slot] = when//1000000
    occur = np.bincount(slot,minlength=288)
    q['duplicates'] = int(np.maximum(occur-1,0).sum())
    for i in np.flatnonzero(occur>1):
        if any(not np.array_equal(v,raw[i],equal_nan=True) for v in vals[slot==i]):
            q['conflicts'] += 1
            raw[i] = np.nan
            stamp[i] = NULL
    return raw,stamp,q


def unpack(r):
    s,d = r['sym'],r['date']
    if r['status'] != 'ok':
        return decode(s,d,None)
    b = path(s,d,r['source']).read_bytes()
    if len(b) != int(r['bytes']) or digest(b) != r['sha256']:
        raise ValueError('Bytes or hash changed: '+s+' '+d)
    if r['etag'] and md5(b).hexdigest()!=r['etag']:
        raise ValueError('Public ETag differs: '+s+' '+d)
    return decode(s,d,b)


def lookup(x):
    jobs = defaultdict(list)
    for row,(s,t) in enumerate(x[['sym','t']].itertuples(index=False,name=None)):
        for k,lag in enumerate(LAGS):
            day,slot = divmod(int(t)-lag,288)
            jobs[s,iso(day)].append((row,k,slot))
    return jobs


def collect(x, manifest, reader=unpack):
    """Read one archive at a time, storing only required endpoints, with no cross-ticker offsets."""
    targets = lookup(x)
    assert len(targets) == len(manifest)
    vals = np.full((len(x),len(LAGS),len(NAMES)),np.nan)
    stamp = np.full((len(x),len(LAGS)),NULL,dtype='int64')
    summary = []
    for i,r in enumerate(manifest,1):
        key = r['sym'],r['date']
        try:
            a,seen,q = reader(r)
        except Exception as exc:
            raise ValueError(f'Could not decode {key}: {exc!r}') from exc
        row,k,slot = np.asarray(targets.pop(key)).T
        vals[row,k] = a[slot]
        stamp[row,k] = seen[slot]
        stats = {f'valid_{name}': int(np.isfinite(a[:,j]).sum()) for j,name in enumerate(NAMES)}
        summary.append(dict(sym=key[0],date=key[1],source=r['source'],status=r['status'],**q,
                            observed=int((seen!=NULL).sum()),**stats,
                            required=len(slot),matched=int((seen[slot]!=NULL).sum())))
        if i % 3000 == 0:
            print(i,'of',len(manifest),'archives checked',flush=True)
    assert not targets
    expected = EPOCH_MS + (x.t.to_numpy(dtype=np.int64)[:,None] - np.array(LAGS))*STEP
    assert ((stamp == NULL) | (stamp == expected)).all()
    assert np.isnan(vals[stamp == NULL]).all()
    return vals, stamp, summary


def divide(num, den):
    ok = (num>0) & (den>0) & np.isfinite(num) & np.isfinite(den)
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=ok)


def expose(x, values, stamp):
    """All features refer to t-1 or earlier, independent of event outcomes or contemporaneous prices."""
    assert values.shape == (len(x),4,6) and stamp.shape == (len(x),4)
    current = stamp[:,0]
    raw = {name: values[:,:,j] for j,name in enumerate(NAMES)}
    raw['px'] = divide(raw['value'],raw['oi'])
    gaps = {key: np.log(divide(raw[a],raw[b])) for key,(a,b) in GAPS.items()}
    use = (raw['oi'][:,0]>0) & (raw['oi'][:,2]>0)
    out = {'sym':x.sym.to_numpy(),'t':x.t.to_numpy(dtype=np.int64),
           'o_asof':pd.arrays.IntegerArray(current.copy(),current==NULL),'o_ok':use}
    for name,v in {**raw,**gaps}.items():
        out['o_'+name] = v[:,0]
    for k,n in enumerate(PERIODS,1):
        for name,a in raw.items():
            if name != 'taker':
                out[f'o_{name}{n}'] = divide(a[:,0],a[:,k])-1
        for name,a in gaps.items():
            out[f'o_{name}{n}'] = a[:,0]-a[:,k]
        px = out[f'o_px{n}']
        dv = out[f'o_oi{n}']
        good = np.isfinite(dv) & np.isfinite(px)
        out[f'o_build{n}'] = np.where(good,(px>0)*np.maximum(dv,0),np.nan)
        out[f'o_cover{n}'] = np.where(good,(px>0)*np.maximum(-dv,0),np.nan)
    result = pd.DataFrame(out)
    assert result[['sym','t']].equals(x[['sym','t']].reset_index(drop=True))
    all_values = result.drop(columns=['sym','t','o_asof','o_ok']).to_numpy()
    assert not np.isinf(all_values).any()
    assert np.isnan(all_values[current==NULL]).all()
    assert np.array_equal(result.o_ok.to_numpy(),result.o_oi15.notna().to_numpy())
    return result


def audit_missing(x,vals,stamp,manifest):
    index = {(r['sym'],r['date']):r['status'] for r in manifest}
    rows = []
    for i,k in np.argwhere(~(vals[:,:,0]>0)):
        s = x.sym.iat[i]
        t = int(x.t.iat[i])
        day = iso((t-LAGS[k])//288)
        reason = index[s,day]
        if reason == 'ok':
            if stamp[i,k] == NULL:
                reason = 'no_exact_timestamp'
            elif np.isnan(vals[i,k,0]):
                reason = 'oi_missing'
            else:
                reason = 'zero_oi'
        rows.append((s,t,LAGS[k],day,reason))
    reasons = dict(Counter(r[-1] for r in rows))
    save_csv('missing_endpoints.csv','sym t lag_steps date reason',rows)
    return reasons


def coverage(x,result):
    status = result.drop(columns=['sym','t']).notna().astype('int64')
    status['o_ok'] = result.o_ok.astype('int64')
    status.insert(0,'samples',1)
    status.insert(1,'case',x.sym.eq(CASE).astype('int64'))
    selectors = [('stage', x.stage), ('year', [iso(i//288)[:4] for i in x.t]),
                 ('month', [iso(i//288)[:7] for i in x.t]), ('case', x.sym.eq(CASE))]
    for name,key in selectors:
        table = status.groupby(key).sum()
        text = table.to_csv(index_label='group' if name=='case' else name,lineterminator='\n')
        save(ROOT/f'coverage_{name}.csv',text.encode())


def build():
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    start = time.monotonic()
    x, manifest = inventory()
    print('Samples',len(x),'daily targets',len(manifest),flush=True)
    vals, stamp, quality = collect(x,manifest)
    result = expose(x,vals,stamp)
    q = pd.DataFrame(quality)
    assert int(q.required.sum()) == len(x)*len(LAGS)
    assert int(q.matched.sum()) == int((stamp!=NULL).sum())
    reasons = audit_missing(x,vals,stamp,manifest)
    coverage(x,result)
    save(ROOT/'quality.csv',q.to_csv(index=False,lineterminator='\n').encode())
    target = ROOT/'features.parquet'
    tmp = ROOT/'features.parquet.part'
    result.to_parquet(tmp,compression='zstd',index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp),result,check_exact=True)
    tmp.replace(target)
    coverage_cols = ['rows','off_grid','wrong_symbol','reordered','duplicates','conflicts','zero_oi',
                     'bad_fields','observed','required','matched']
    p = psutil.Process().memory_info()
    summary = dict(events=len(x), days=x.assign(day=x.t//288).drop_duplicates(['sym','day']).shape[0],
                   case_events=int(x.sym.eq(CASE).sum()), case_usable=int(result.o_ok[x.sym.eq(CASE)].sum()),
                   statuses=dict(Counter(q.status)), observed=int(result.o_asof.notna().sum()),
                   usable=int(result.o_ok.sum()), total_columns=len(result.columns), missing_endpoints=reasons,
                   audit={k:int(q[k].sum()) for k in coverage_cols},
                   features_sha256=digest(target.read_bytes()), peak_rss_bytes=int(getattr(p,'peak_wset',p.rss)),
                   elapsed_seconds=round(time.monotonic()-start,2))
    save(ROOT/'summary.json',(json.dumps(summary,indent=2)+'\n').encode())
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    build()
