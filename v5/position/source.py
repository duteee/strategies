"""Frozen V5 signal keys and public USD-M metrics archives. No credentials or account requests."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from hashlib import sha256, md5
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import csv
import io
import json
import random
import re
import threading
import time
import zipfile

import numpy as np
import pandas as pd
import requests

if not __debug__:
    raise RuntimeError('Keep assertions enabled when reading archive manifests')

ROOT = Path(__file__).resolve().parent
V3 = ROOT.parents[1]/'v3'/'interest'
SOURCE = ROOT.parent/'events.parquet'
DAYS = ROOT.parent/'days.csv'
RAW = ROOT/'raw'
FIRST = ROOT/'first'
PFX = 'data/futures/um/daily/metrics/'
CDN = 'https://data.binance.vision/'
LIST = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
EPOCH = date(2024, 7, 1)
EPOCH_MS = 1719792000000
STEP = 300000
CASE = 'FIGHTUSDT'
TLS = threading.local()
LOCK = threading.Lock()
SLOT = 0.
PAUSE = 0.
CHANNELS = {'v3': V3/'raw', 'v3_4h': V3/'raw4h', 'v5': RAW}


def digest(body):
    return sha256(body).hexdigest()


def iso(d):
    return (EPOCH + timedelta(days=int(d))).isoformat()


def pick(s, day):
    return s == CASE or int(digest((s+iso(day)).encode('utf-8')),16) % 10 == 0


def select():
    x = pd.read_parquet(SOURCE, columns=['sym', 't', 'stage'])
    assert not x.isna().any().any() and not x.duplicated(['sym','t']).any()
    assert x.sym.str.isalnum().all() and x.sym.str.endswith('USDT').all()
    assert pd.api.types.is_integer_dtype(x.t) and x.t.min() >= -367776 and x.t.max() < 896*288
    y = pd.read_csv(DAYS, usecols=['sym', 'day', 'sample', 'date'])
    assert not y.duplicated(['sym','day']).any()
    assert all(r.date == iso(r.day) and bool(r.sample) == pick(r.sym, r.day) for r in y.itertuples())
    idx = pd.MultiIndex.from_frame(y[['sym','day']])
    row_day = pd.MultiIndex.from_arrays([x.sym, x.t//288])
    ind = idx.get_indexer(row_day)
    assert (ind >= 0).all() and len(np.unique(ind)) == len(y)
    z = x.iloc[np.flatnonzero(y['sample'].to_numpy()[ind])].reset_index(drop=True)
    return z


def tasks(x):
    # t-1, t-2, t-4, t-13 occupy at most two consecutive dates.
    result = set()
    for lag in (1,13):
        days = pd.DataFrame({'s': x.sym, 'day': (x.t-lag)//288}).drop_duplicates()
        result.update((s,iso(day)) for s,day in days.itertuples(index=False,name=None))
    return sorted(result, key=lambda k:(k[1],k[0]))


def old_manifest():
    cache = {}
    for file, src in [('manifest.csv','v3'), ('manifest4h.csv','v3_4h')]:
        with (V3/file).open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                key = r['sym'],r['date']
                if r['sha256']=='404':
                    continue
                assert key not in cache and re.fullmatch('[0-9a-f]{64}',r['sha256'])
                cache[key] = src,int(r['bytes']),r['sha256']
    return cache


def path(s,d,src='v5'):
    return CHANNELS[src]/s/f'{s}-metrics-{d}.zip'


def save(p,content):
    tmp = p.with_suffix(p.suffix+'.part')
    tmp.write_bytes(content)
    tmp.replace(p)


def save_csv(p,fields,items):
    text = io.StringIO()
    w = csv.writer(text,lineterminator='\n')
    w.writerow(fields.split())
    w.writerows(items)
    save(ROOT/p,text.getvalue().encode('utf-8'))


def request(url, params=None, allow_missing=False):
    global SLOT, PAUSE
    if not hasattr(TLS,'session'):
        TLS.session = requests.Session()
    for attempt in range(6):
        while True:
            with LOCK:
                now = time.monotonic()
                gap = max(PAUSE,SLOT) - now
                if gap <= 0:
                    SLOT = now + 1./36.
                    break
            time.sleep(gap+random.random()/400.)
        try:
            r = TLS.session.get(url, params=params, timeout=(8,24))
            if r.status_code in (418,429,503):
                wait = r.headers.get('Retry-After','30')
                delay = max(30,int(wait) if wait.isdigit() else 30)
                print('Paused on',r.status_code,'for',delay,'s',flush=True)
                with LOCK:
                    PAUSE = max(PAUSE,time.monotonic()+delay)
                continue
            if allow_missing and r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(1+attempt*2+random.random())
    raise RuntimeError('Exceeded retries for '+url)


def first_record(s):
    p = FIRST/(s+'.xml')
    prefix = PFX+s+'/'
    if not p.is_file():
        prefix += s+'-metrics-20'
    body = p.read_bytes() if p.is_file() else request(LIST, {'prefix':prefix,'max-keys':'2'}).content
    xml = ET.fromstring(body)
    prefix = xml.findtext('{*}Prefix')
    assert prefix in (PFX+s+'/', PFX+s+'/'+s+'-metrics-20')
    keys = [row.findtext('{*}Key') for row in xml.findall('{*}Contents')]
    assert all(k.startswith(prefix) for k in keys)
    if keys:
        match = re.fullmatch(re.escape(PFX+s+'/'+s)+r'-metrics-(\d{4}-\d\d-\d\d)\.zip',keys[0])
        if not match:
            raise ValueError(keys[0])
        earliest = match[1]
    else:
        assert xml.findtext('{*}IsTruncated') == 'false'
        earliest = ''
    if not p.is_file():
        save(p,body)
    return s,earliest,digest(body)


def plan(update=False):
    x = select()
    jobs = tasks(x)
    old = old_manifest()
    keys = [(s,d) for s,d in jobs if (s,d) not in old]
    early = sorted({s for s,d in keys if d < '2021-12-01'})
    print(len(x),'events',len(jobs),'jobs',len(keys),'new targets',len(early),'early symbols',flush=True)
    FIRST.mkdir(exist_ok=True)
    with ThreadPoolExecutor(7) as pool:
        first = list(pool.map(first_record,early))
    save_csv('first.csv','sym first_date sha256',first)
    earliest = {s:d for s,d,_ in first}
    goals = []
    for s,d in jobs:
        if (s,d) in old:
            src = old[s,d][0]
        elif s in earliest and (not earliest[s] or d < earliest[s]):
            src = 'before_archive' if earliest[s] else 'empty_directory'
        else:
            src = 'v5'
        goals.append((s,d,src))
    lock = ROOT/'scope.json'
    info = {'events_sha256':digest(SOURCE.read_bytes()),'days_sha256':digest(DAYS.read_bytes()),
            'rows':len(x),'jobs':len(jobs),'sources':dict(Counter(r[2] for r in goals)),
            'v3_manifests':{n:digest((V3/n).read_bytes()) for n in ('manifest.csv','manifest4h.csv')}}
    if not update and lock.exists() and info != json.loads(lock.read_bytes()):
        raise RuntimeError('Source scope changed')
    save_csv('jobs.csv','sym date source',goals)
    save(lock,(json.dumps(info,indent=2)+'\n').encode())
    print(info,flush=True)


def validate(body,s,d):
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        n = f'{s}-metrics-{d}.csv'
        if z.namelist() != [n]:
            raise ValueError(z.namelist())
        if z.getinfo(n).file_size > 2_000_000:
            raise ValueError('Oversized CSV')
        raw = z.read(n)
        if not raw.startswith((b'create_time,symbol,',b'\xef\xbb\xbfcreate_time,symbol,')):
            raise ValueError(raw[:100])
    return digest(body)


def fetch(workers):
    assert 1 <= workers <= 16
    with (ROOT/'jobs.csv').open(encoding='utf-8') as f:
        jobs = list(csv.reader(f))[1:]
    previous = {}
    if (ROOT/'manifest.csv').exists():
        with (ROOT/'manifest.csv').open(encoding='utf-8') as f:
            previous = {(r['sym'],r['date']):r for r in csv.DictReader(f)}
    cache = old_manifest()
    for s,d,src in jobs:
        if src == 'v5':
            (RAW/s).mkdir(parents=True,exist_ok=True)

    def one(item):
        s,d,src = item
        try:
            if src not in CHANNELS:
                return s,d,src,src,0,'',''
            f = path(s,d,src)
            if src != 'v5':
                h = validate(f.read_bytes(),s,d)
                assert (src,f.stat().st_size,h) == cache[s,d]
                return s,d,src,'ok',f.stat().st_size,h,''
            if (s,d) in previous and previous[s,d]['source']=='v5':
                old = previous[s,d]
                if old['status']=='404':
                    return s,d,src,'404',0,'',''
                if old['status']=='ok' and f.exists():
                    b = f.read_bytes()
                    assert validate(b,s,d)==old['sha256'] and len(b)==int(old['bytes'])
                    return s,d,src,'ok',len(b),old['sha256'],old['etag']
            r = request(CDN+PFX+s+'/'+f.name,allow_missing=True)
            if r is None:
                return s,d,src,'404',0,'',''
            b = r.content
            tag = r.headers.get('ETag','').strip('"')
            assert not tag or md5(b).hexdigest() == tag, tag
            assert int(r.headers.get('Content-Length',len(b))) == len(b)
            h = validate(b,s,d)
            if not f.exists():
                save(f,b)
            elif digest(f.read_bytes()) != h:
                raise ValueError('Archived bytes changed')
            return s,d,src,'ok',len(b),h,tag
        except Exception as e:
            print('Error',s,d,repr(e),flush=True)
            return s,d,src,'error',0,'',''

    start = time.monotonic()
    out = []
    print(len(jobs),'jobs',workers,'workers',flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for i,r in enumerate(pool.map(one,jobs),1):
            out.append(r)
            if not i % 300 or i == len(jobs):
                save_csv('manifest.csv','sym date source status bytes sha256 etag',out)
                elapsed = time.monotonic()-start
                counts = Counter(r[3] for r in out)
                print(i,len(jobs),r[1],round(elapsed,2),'s',round(i/elapsed,1),'jobs/s',dict(counts),flush=True)
    if counts['error']:
        raise ValueError('Unverified files')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['plan','fetch'])
    p.add_argument('--workers',type=int,default=14,choices=range(1,17))
    p.add_argument('--update',action='store_true')
    args = p.parse_args()
    if args.mode=='plan':
        plan(args.update)
    else:
        fetch(args.workers)
