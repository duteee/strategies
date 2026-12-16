"""Cross-source verification of published artifacts. No returns or labels."""
import argparse
import csv
import json
import io
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5,sha256
import zipfile

import numpy as np
import pandas as pd

from catalog import ROOT,RAW,MONTHS,fetch
from download import filepath
from supplement import DIR
from quality import FIVEM,HOUR


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def check_file(r):
    path=filepath(r.sym,r.month,r.field)
    body=path.read_bytes()
    assert len(body)==r.bytes==r.size, path
    assert sha256(body).hexdigest()==r.sha256, path
    assert md5(body).hexdigest()==r.etag, path
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        assert z.namelist()==[r.key.split('/')[-1][:-4]+'.csv']
        with z.open(z.namelist()[0]) as f:
            header=int(not f.readline().decode('utf-8-sig').split(',')[0].isdigit())
            assert header==r.header


def inspect_api(a,m,q):
    """Require disjoint ZIP and API bins, and record any settlements without a tradable reference."""
    rows=[]
    for r in a.itertuples(index=False):
        p = DIR/f'{r.sym}-{r.month}.json'
        orig = DIR/f'{r.sym}-{r.month}.response'
        assert sha(p)==r.sha256 and sha(orig)==r.raw_sha256
        y=json.loads(p.read_bytes())
        assert len(y)==r.rows and ((y==json.loads(orig.read_bytes())) or r.status=='invalid_symbol')
        s=pd.Timestamp(r.month+'-01',tz='UTC')
        lo=int(s.timestamp())*1000
        hi=int((s+pd.offsets.MonthBegin()).timestamp())*1000
        times=np.array([int(item['fundingTime']) for item in y],dtype='int64')
        assert ((times>=lo)&(times<hi)).all() and (np.diff(times)>=0).all()
        assert all(item['symbol']==r.sym and np.isfinite(float(item['fundingRate'])) for item in y)
        bins=times//FIVEM*FIVEM
        assert len(bins)-len(np.unique(bins))==r.same_5m
        if (r.sym,r.month,'5m') not in m.index:
            continue
        assert (r.sym,r.month,'fundingRate') not in m.index
        header=0 if int(m.loc[(r.sym,r.month,'5m'),'header']) else None
        ref=pd.read_csv(filepath(r.sym,r.month,'5m'),header=header,usecols=[0,5,7]).to_numpy()
        active=ref[(ref[:,1]>0)&(ref[:,2]>0),0]
        match=np.isin(bins,ref[:,0])
        live=np.isin(bins,active)
        rows.append(dict(sym=r.sym,month=r.month,api_rows=len(y),active_bars=len(active),
                          timestamps_matched=int(match.sum()),timestamps_active=int(live.sum()),
                          funding_missing=len(y)==0,missing_mark=r.no_mark))
    fixed=pd.DataFrame(rows)
    if len(fixed):
        fixed.to_csv(ROOT/'api_checks.csv',index=False)
        q=q.merge(fixed,on=['sym','month'],how='left',validate='1:1')
    else:
        q['api_rows']=0
    return q


def run(wait,partial):
    required=['manifest.csv','quality.csv','catalog.csv','api_manifest.csv','no_bars.csv','official.csv']
    until=time.monotonic()+1800
    while True:
        missing=[n for n in required if not (ROOT/n).exists()]
        if not missing:
            manifest,q,catalog,api,absent,official=[pd.read_csv(ROOT/n,dtype={'etag':str,'sha256':str}) for n in required]
            if partial or (len(manifest)==len(catalog) and len(q)==len(catalog[['sym','month']].drop_duplicates())
                           and len(official)==84 and len(api)==48 and (ROOT/'coverage.json').is_file()):
                break
        if not wait or time.monotonic()>until:
            raise ValueError('Not all source inventories complete')
        time.sleep(5)
    assert tuple(sorted(catalog.month.unique()))==MONTHS
    pair=['sym','month']
    idcols=pair+['field']
    assert not catalog.duplicated(idcols).any() and not manifest.duplicated(idcols).any()
    bars=set(map(tuple,catalog.loc[catalog.field.eq('5m'),pair].to_numpy()))
    rates=set(map(tuple,catalog.loc[catalog.field.eq('fundingRate'),pair].to_numpy()))
    assert bars|rates==set(map(tuple,pd.read_csv(ROOT/'universe.csv')[pair].to_numpy()))
    assert set(zip(api.sym,api.month))==bars-rates
    assert set(zip(absent.sym,absent.month))==rates-bars
    for r in absent.itertuples():
        assert sha(ROOT/'absent'/f'{r.sym}-{r.month}.xml')==r.response_sha256
    if partial:
        catalog=catalog[catalog.month<=q.month.max()]
        manifest=manifest[manifest.month<=q.month.max()]
    merged=manifest.merge(catalog,on=idcols,how='outer',indicator=True,validate='1:1')
    assert merged._merge.eq('both').all() and merged.status.eq('ok').all()
    with ThreadPoolExecutor(3) as pool:
        for _ in pool.map(check_file,merged.itertuples(index=False)):
            pass
    checks=official.merge(merged,on=idcols+['sha256'],how='inner',validate='1:1')
    if not partial:
        assert len(checks)==len(official)==2*len(MONTHS)
    for r in checks.itertuples():
        p=ROOT/'checksums'/r.proof_path.split('/')[-1]
        assert p.read_text(encoding='ascii').strip().split()[0]==r.sha256
    assert not q.duplicated(pair).any()
    assert set(zip(q.sym,q.month))==set(zip(catalog.sym,catalog.month))
    q=inspect_api(api,manifest.set_index(idcols),q)
    q['active_rows']=q.bar_rows-q.no_volume
    q['active_month']=q.active_rows.gt(0)
    q['only_zero']=q.active_rows.eq(0)
    q['all_rates']=q.funding_rows.fillna(0)+q.api_rows.fillna(0)
    q['missing_all_rates']=q.all_rates.eq(0)
    h=manifest.groupby(['month','field','header']).size().rename('archives').reset_index()
    h.to_csv(ROOT/'header_counts.csv',index=False)
    active=q[q.active_month]
    print('Through',q.month.max(),len(manifest),'archives',len(q),'contract months',flush=True)
    print('Symbols',q.sym.nunique(),'with positive volume',active.sym.nunique(),flush=True)
    print('Only zero volume',q.only_zero.sum(),'missing all rates',q.missing_all_rates.sum(),
          'of which active',active.missing_all_rates.sum(),flush=True)
    q[q.only_zero][['sym','month','bar_rows','all_rates']].to_csv(ROOT/'inactive.csv',index=False)
    totals=['no_bars','no_funding','bar_rows','active_rows','no_volume','active_month','only_zero','holes',
            'funding_rows','api_rows','all_rates','missing_all_rates','funding_without_bar','unusual_interval',
            'duplicate_funding_hour','bad_bar','off_grid','duplicates','unsorted','invalid_funding']
    bytime=q.groupby('month')[totals].sum().astype('int64')
    bytime.insert(0,'contract_months',q.groupby('month').size())
    bytime.to_csv(ROOT/'monthly.csv')
    print('Totals',bytime.sum().to_dict(),flush=True)
    windows=q.loc[~q.no_bars,['sym','month','bar_first','bar_last']].sort_values(pair).copy()
    windows['prev']=windows.groupby('sym').bar_last.shift()
    windows['gap_bars']=(windows.bar_first-windows.prev)/FIVEM-1
    assert not windows.gap_bars.lt(0).any()
    broken=windows[windows.gap_bars.gt(0)]
    broken.convert_dtypes().to_csv(ROOT/'calendar_breaks.csv',index=False)
    q.loc[q.holes.gt(0),['sym','month','holes','longest_hole']].to_csv(ROOT/'interior_holes.csv',index=False)
    print('Cross-month breaks',len(broken),flush=True)
    if not partial:
        d=json.loads((ROOT/'coverage.json').read_text())
        for k,hsh in d.items():
            if k.startswith('sha256_'):
                assert sha(ROOT/k[7:])==hsh
        result={k:int(v) for k,v in bytime.sum().to_dict().items()}
        result.update(archives=len(manifest),total_bytes=int(manifest.bytes.sum()),symbols=q.sym.nunique(),
                      symbols_with_volume=active.sym.nunique(),missing_rates_active=int(active.missing_all_rates.sum()),
                      calendar_breaks=len(broken),official_checks=len(official))
        (ROOT/'overview.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        files=required+['universe.csv','coverage.json','overview.json','monthly.csv','api_checks.csv',
                        'header_counts.csv','calendar_breaks.csv','interior_holes.csv','inactive.csv']
        files+=['catalog.py','download.py','prefetch.py','quality.py','supplement.py','official.py','absent.py','audit.py']
        files+=['../../v2/ext/fetch.py']
        (ROOT/'files.sha256').write_text(''.join(f'{sha(ROOT/f)} {f}\n' for f in files),encoding='utf-8',newline='\n')
        print('Final hashes recorded',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    p.add_argument('--partial',action='store_true',help='Audit completed months without publishing a final hash')
    a=p.parse_args()
    run(a.wait,a.partial)
