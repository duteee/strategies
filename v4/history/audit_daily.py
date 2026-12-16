"""Validate the daily supplement against S3 and the raw monthly grid. Never overwrite a monthly timestamp."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import md5,sha256
import argparse
import json
from xml.etree import ElementTree as ET
import pandas as pd
import numpy as np

from catalog import ROOT, fetch
from download import filepath
from quality import FIVEM
from daily import source,DAILY


def index(pair):
    s,m=pair
    key=f'data/futures/um/daily/klines/{s}/5m/{s}-5m-{m}-'
    p=ROOT/'daily_index'/f'{s}-{m}.xml'
    if not p.exists():
        data=fetch.get(fetch.LIST,{'prefix':key})
        p.write_bytes(data)
    tree=ET.fromstring(p.read_bytes())
    assert tree.findtext('{*}IsTruncated')=='false'
    return {e.findtext('{*}Key').split('/')[-1]:e.findtext('{*}ETag').strip('"')
            for e in tree.findall('{*}Contents') if e.findtext('{*}Key').endswith('.zip')}


def inspect(partial):
    (ROOT/'daily_index').mkdir(exist_ok=True)
    table=pd.read_csv(ROOT/'daily_manifest.csv',dtype={'sha256':str})
    pairs=sorted(set(zip(table.sym,table.month)))
    with ThreadPoolExecutor(2) as pool:
        etags={k:v for item in pool.map(index,pairs) for k,v in item.items()}
    monthly=pd.read_csv(ROOT/'manifest.csv').set_index(['sym','month','field'])
    required=source()
    if not partial:
        assert set(required)==set(zip(table.sym,table.date))
    results=[]
    for (s,m),group in table.groupby(['sym','month']):
        h=int(monthly.loc[(s,m,'5m'),'header'])
        bars=pd.read_csv(filepath(s,m,'5m'),header=0 if h else None).to_numpy(dtype='float64')
        original=bars[:,0].astype('int64')
        assert (np.diff(original)>0).all()
        if (s,m,'fundingRate') in monthly.index:
            rates=pd.read_csv(filepath(s,m,'fundingRate'),usecols=[0]).iloc[:,0].to_numpy(dtype='int64')
        else:
            fund=json.loads((ROOT/'api'/'fundingRate'/f'{s}-{m}.json').read_bytes())
            rates=np.array([int(u['fundingTime']) for u in fund],dtype='int64')
        rates=rates//FIVEM*FIVEM
        for r in group.itertuples(index=False):
            file=f'{s}-5m-{r.date}.zip'
            assert r.missing_requested==len(required[(s,r.date)])
            entry=dict(sym=s,month=m,date=r.date,requested=r.missing_requested,matched=r.matched,
                       unavailable=r.missing_requested-r.matched,overlap=0,active=0,restored_settlements=0)
            if r.status=='404':
                assert file not in etags and r.matched==0
            else:
                p=DAILY/f'{s}-{r.date}.zip'
                payload=p.read_bytes()
                assert md5(payload).hexdigest()==etags[file]
                assert sha256(payload).hexdigest()==r.sha256
                data=pd.read_csv(p,header=0 if r.header else None).to_numpy(dtype='float64')
                t=data[:,0].astype('int64')
                overlap=np.isin(t,original)
                if overlap.any():
                    ref=bars[np.searchsorted(original,t[overlap])]
                    # Verify every OHLC, both amount fields, trade count, take volume fields and timestamps.
                    np.testing.assert_array_equal(ref[:,:11],data[overlap,:11])
                new=t[~overlap]
                assert set(new)<=required[(s,r.date)] and len(new)==r.matched
                liquid=(data[:,5]>0)&(data[:,7]>0)&(data[:,8]>0)
                entry['active']=int((liquid&~overlap).sum())
                entry['overlap']=int(overlap.sum())
                entry['restored_settlements']=int(np.isin(rates,new).sum())
            results.append(entry)
    d=pd.DataFrame(results)
    d.to_csv(ROOT/'daily_checks.csv',index=False)
    summed=d.groupby('month')[['requested','matched','unavailable','overlap','active','restored_settlements']].sum()
    summed.to_csv(ROOT/'daily_by_month.csv')
    print(summed.to_string())
    print('Totals',summed.sum().to_dict())
    print('Archives verified',int(table.status.eq('ok').sum()),'without daily file',int(table.status.eq('404').sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    inspect(p.parse_args().partial)
