"""Check hashes and data coverage of the December supplement only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5,sha256
import json
from pathlib import Path
import sys

import pandas as pd
import numpy as np
from fetch_december import ROOT,COLS,SYMS,START,STOP
from ext.fetch import get,LIST,ET


def inventory(sym):
    prefix=f'data/futures/um/daily/klines/{sym}/5m/{sym}-5m-2026-12-'
    xml=ET.fromstring(get(LIST,{'prefix':prefix}))
    assert xml.findtext('{*}IsTruncated')=='false'
    return {e.findtext('{*}Key'):e.findtext('{*}ETag').strip('"') for e in xml.findall('{*}Contents')
            if e.findtext('{*}Key').endswith('.zip')}


def main():
    inv=ROOT/'s3.json'
    if inv.exists():
        inventory_map=json.loads(inv.read_text(encoding='utf-8'))
    else:
        with ThreadPoolExecutor(4) as pool:
            inventory_map={k:v for chunk in pool.map(inventory,SYMS) for k,v in chunk.items()}
        inv.write_text(json.dumps(inventory_map,sort_keys=True,indent=2),encoding='utf-8')
    catalog=pd.read_csv(ROOT/'daily.csv',dtype={'sha256':str})
    assert len(catalog)==130 and not catalog.key.duplicated().any()
    for r in catalog.itertuples():
        if r.sha256=='404':
            assert r.key not in inventory_map
            continue
        data=(ROOT/'raw'/r.key.split('/')[-1]).read_bytes()
        assert md5(data).hexdigest()==inventory_map[r.key]
        assert sha256(data).hexdigest()==r.sha256
    m=pd.read_csv(ROOT/'manifest.csv')
    assert set(m.sym)==set(SYMS) and len(m)==len(SYMS)
    for r in m.itertuples():
        bars=ROOT/'bars'/(r.sym+'.csv')
        funding=ROOT/'funding'/(r.sym+'.json')
        assert sha256(bars.read_bytes()).hexdigest()==r.bars_sha256
        assert sha256(funding.read_bytes()).hexdigest()==r.funding_sha256
        df=pd.read_csv(bars)
        assert list(df.columns)==COLS and len(df)==r.rows
        if len(df):
            np.testing.assert_array_equal(df.open_time,np.arange(START,STOP,300000))
        rates=json.loads(funding.read_bytes())
        assert rates==json.loads((ROOT/'raw'/(r.sym+'.json')).read_bytes())
        assert len(rates)==r.rates
        ts=np.array([row['fundingTime'] for row in rates],dtype=np.int64)
        assert len(set(ts//300000))==len(ts)
        if len(ts):
            assert ((ts-START)%3600000<300000).all()
            assert (np.diff(ts//3600000)<=8).all()
    print(f'{len(m)} symbols, {len(catalog)} expected archives, {(catalog.sha256!="404").sum()} present, '
          f'{m.rows.sum()} bars, {m.active.sum()} active, {m.rates.sum()} rates')
    files=['manifest.csv','daily.csv','s3.json','fetch_december.py','verify.py']
    (ROOT/'inputs.sha256').write_text(''.join(f'{sha256((ROOT/f).read_bytes()).hexdigest()} {f}\n'
                                             for f in files),encoding='utf-8',newline='\n')


if __name__=='__main__':
    main()
