"""Public Binance USD-M monthly archives. This script reads no account or live venue data."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import random
import threading
import time
from xml.etree import ElementTree as ET

import requests

ROOT = Path(__file__).resolve().parent
LIST = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
BASE = 'https://data.binance.vision/'
PFX = 'data/futures/um/monthly/'
MONTHS = tuple(f'{2024 + (i-1)//12}-{(i-1)%12+1:02d}' for i in range(7,19))
TLS = threading.local()


def get(url, params=None):
    if not hasattr(TLS, 'session'):
        TLS.session = requests.Session()
    for i in range(6):
        try:
            r = TLS.session.get(url, params=params, timeout=(8,25))
            if r.status_code == 404 and params is None:
                return None
            if r.status_code in (418,429):
                time.sleep(max(30, int(r.headers.get('Retry-After',30))))
                continue
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i == 5:
                raise
            time.sleep(1 + i + random.random())
    raise RuntimeError('Retry limit exceeded: ' + url)


def pages(prefix, split=False):
    params = {'prefix':PFX+prefix}
    if split:
        params['delimiter']='/'
    while True:
        root = ET.fromstring(get(LIST,params))
        yield root
        if root.findtext('{*}IsTruncated') != 'true':
            return
        nxt = root.findtext('{*}NextMarker') if split else root.findall('{*}Contents')[-1].findtext('{*}Key')
        assert nxt and nxt > params.get('marker', '')
        params['marker'] = nxt


def dirs(prefix):
    return sorted({e.text.rstrip('/').split('/')[-1] for page in pages(prefix,True)
                   for e in page.findall('{*}CommonPrefixes/{*}Prefix') if e.text.endswith('USDT/')})


def objects(prefix, months=MONTHS):
    rows = []
    for doc in pages(prefix):
        for e in doc.findall('{*}Contents'):
            k = e.findtext('{*}Key')
            if not k.endswith('.zip') or k[-11:-4] not in months:
                continue
            kind, sym, *rest = k[len(PFX):].split('/')
            if not sym.endswith('USDT'):
                continue
            field = 'fundingRate' if kind=='fundingRate' else '5m'
            m = k[-11:-4]
            assert rest[-1] == f'{sym}-{field}-{m}.zip' and sym.isalnum(), k
            rows.append((sym,m,field,int(e.findtext('{*}Size')),e.findtext('{*}ETag').strip('"'),k))
    return rows


def write(name, columns, rows):
    path = ROOT/name
    with path.with_suffix('.tmp').open('w',encoding='utf-8',newline='') as fp:
        w = csv.writer(fp)
        w.writerow(columns.split())
        w.writerows(rows)
    path.with_suffix('.tmp').replace(path)


def inventory(workers=10):
    fields = dirs('fundingRate/')
    klines = dirs('klines/')
    print('Catalog directories',len(fields),len(klines),flush=True)
    prefixes = sorted({'fundingRate/'+s[0] for s in fields})
    with ThreadPoolExecutor(workers) as pool:
        fund = sorted(row for result in pool.map(objects,prefixes) for row in result)
    print('Published funding',len(fund),len({r[0] for r in fund}),flush=True)
    write('funding_catalog.csv','sym month field size etag key',fund)
    # Enumerate actual kline archives too, to find instruments with missing funding months.
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(objects,'klines/'+s+'/5m/') for s in klines]
        bars = []
        for i,task in enumerate(as_completed(futures),1):
            bars.extend(task.result())
            if i%200==0:
                print('Kline inventory',i,'of',len(klines),flush=True)
    data = sorted(fund+bars)
    assert len({r[:3] for r in data}) == len(data)
    write('catalog.csv','sym month field size etag key',data)
    write('universe.csv','sym month',sorted({(s,m) for s,m,*_ in data}))
    print('Klines',len(bars),len({r[0] for r in bars}),flush=True)


if __name__ == '__main__':
    inventory(12)
