"""Per-month integrity tests. Does not produce signals, returns, labels or backtests."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
from catalog import ROOT,RAW,MONTHS
import io,zipfile

KCOLS = ['open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'quote_volume', 'count',
         'taker_buy_volume','taker_buy_quote_volume','ignore']
FCOLS = ['calc_time','funding_interval_hours','last_funding_rate']
FIVEM = 300000
HOUR = 12 * FIVEM


def matrix(path, digest, names):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f'Broken hash {path.name}')
    with zipfile.ZipFile(path) as ar:
        first=ar.open(ar.namelist()[0]).readline().decode('utf-8-sig').split(',')[0]
    d = pd.read_csv(path,names=names if first.isdigit() else None)
    if list(d.columns)!=names or not len(d):
        raise ValueError(f'Unexpected schema {path.name}: {d.columns}')
    return d.to_numpy(dtype=np.float64)


def check(job):
    sym,m,hashes = job
    start = pd.Timestamp(m+'-01',tz='UTC')
    lo = int(start.timestamp())*1000
    hi = int((start+pd.offsets.MonthBegin()).timestamp())*1000
    row = {'sym':sym,'month':m,'no_bars':'5m' not in hashes,'no_funding':'fundingRate' not in hashes}
    idx = stamps = None
    if '5m' in hashes:
        a = matrix(RAW/'5m'/f'{sym}-{m}.zip',hashes['5m'],KCOLS)
        idx = a[:,0].astype('int64')
        delta = np.diff(idx)
        gap = np.maximum(delta//FIVEM - 1,0)
        invalid = (~np.isfinite(a).all(axis=1) | (a[:,1:5].min(axis=1)<=0) |
                   (a[:,2] < np.maximum(a[:,1],a[:,4])) | (a[:,3] > np.minimum(a[:,1],a[:,4])) |
                   (a[:,[5,7,8,9,10]].min(axis=1)<0) | (a[:,6]-a[:,0]!=FIVEM-1))
        row.update(bar_rows=len(a),bar_first=int(idx.min()),bar_last=int(idx.max()),
                   duplicates=len(idx)-len(np.unique(idx)),unsorted=int((delta<0).sum()),
                   off_grid=int(((idx%FIVEM!=0)|(idx<lo)|(idx>=hi)).sum()),bad_bar=int(invalid.sum()),
                   no_volume=int(((a[:,5]==0)|(a[:,7]==0)|(a[:,8]==0)).sum()),
                   taker_gt_all=int(((a[:,9]>a[:,5]+1e-6)|(a[:,10]>a[:,7]+1e-6)).sum()),
                   holes=int(gap.sum()),longest_hole=int(gap.max(initial=0)),
                   leading_absent=(int(idx.min())-lo)//FIVEM,trailing_absent=(hi-int(idx.max()))//FIVEM-1)
    if 'fundingRate' in hashes:
        a = matrix(RAW/'fundingRate'/f'{sym}-{m}.zip',hashes['fundingRate'],FCOLS)
        stamps = a[:,0].astype('int64')
        delta = np.diff(stamps)
        aligned = (stamps//HOUR)*HOUR
        row.update(funding_rows=len(a),funding_first=int(stamps.min()),funding_last=int(stamps.max()),
                   duplicate_funding_hour=len(stamps)-len(np.unique(aligned)),unsorted_funding=int((delta<0).sum()),
                   invalid_funding=int(((stamps<lo)|(stamps>=hi)|(~np.isfinite(a).all(axis=1))|
                                        (a[:,1]<=0)|(a[:,1]>24)).sum()),
                   max_ms_after_hour=int(np.max(stamps%HOUR)),
                   unusual_interval=int((np.diff(aligned)!=a[1:,1]*HOUR).sum()),
                   after_5m=int(((stamps%HOUR)>=FIVEM).sum()))
    if idx is not None and stamps is not None:
        marks = (stamps//FIVEM)*FIVEM
        row['funding_without_bar'] = int((~np.isin(marks,idx)).sum())
    return row


def summarize(table):
    measures = ['no_bars','no_funding','bar_rows','duplicates','unsorted','off_grid','bad_bar','no_volume',
                'taker_gt_all','holes','leading_absent','trailing_absent','funding_rows','duplicate_funding_hour',
                'unsorted_funding','invalid_funding','unusual_interval','after_5m','funding_without_bar']
    stats = {c:int(table[c].sum()) for c in measures}
    for c in ['longest_hole','max_ms_after_hour']:
        stats[c] = int(table[c].max())
    stats.update(symbols=table.sym.nunique(),symbol_months=len(table),months=table.month.nunique(),
                 with_5m=table.loc[~table.no_bars,'sym'].nunique(),with_funding=table.loc[~table.no_funding,'sym'].nunique())
    return stats


def run(wait=False,resume=False):
    catalog = pd.read_csv(ROOT/'catalog.csv')
    all_rows = []
    if resume and (ROOT/'quality.csv').exists():
        all_rows=pd.read_csv(ROOT/'quality.csv').to_dict('records')
    complete={r['month'] for r in all_rows}
    for m in MONTHS:
        if m in complete:
            continue
        deadline = time.monotonic()+300
        while True:
            manifest = pd.read_csv(ROOT/'manifest.csv',keep_default_na=False)
            cur = manifest[manifest.month==m]
            if len(cur)==len(catalog[catalog.month==m]):
                break
            if not wait or time.monotonic()>deadline:
                raise ValueError(f'Incomplete {m}')
            time.sleep(2)
        if (cur.status!='ok').any():
            raise ValueError(f'Unchecked archives {m}')
        args = [(s,m,dict(zip(v.field,v.sha256))) for s,v in cur.groupby('sym')]
        with ThreadPoolExecutor(3) as executor:
            rows = list(executor.map(check,args))
        all_rows += rows
        table = pd.DataFrame(all_rows).convert_dtypes()
        table.to_csv(ROOT/'quality.tmp',index=False)
        for k in range(20):
            try:
                (ROOT/'quality.tmp').replace(ROOT/'quality.csv')
                break
            except PermissionError:
                if k==19:
                    raise
                time.sleep(.25)
        print(m, summarize(pd.DataFrame(rows)),flush=True)
    table = pd.DataFrame(all_rows).convert_dtypes()
    assert set(zip(table.sym,table.month))==set(zip(catalog.sym,catalog.month))
    report = summarize(table)
    for f in ['universe.csv','manifest.csv','catalog.csv','quality.csv']:
        report['sha256_'+f] = hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    (ROOT/'coverage.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Complete',report,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true',help='Wait up to five minutes for each download month')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    run(args.wait,args.resume)


