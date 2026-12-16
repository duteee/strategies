"""Read the parent's December 5m source and supplement only unavailable taker/count controls."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import zipfile
from collections import defaultdict

import numpy as np

from sample import HOME, ROOT, EPOCH
from signals import EPOCH_MS, MS

DEC = (dt.date(2026,12,1)-EPOCH).days*288
END = (dt.date(2026,12,14)-EPOCH).days*288
MANIFEST = ROOT.parent/'dec'/'manifest.csv'


def read_daily(row):
    path=(ROOT.parent/row['file']).resolve()
    if not path.is_relative_to(HOME): raise ValueError('Unexpected December source')
    blob=path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=row['sha256']: raise ValueError(path)
    day=(dt.date.fromisoformat(row['day'])-EPOCH).days
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if len(z.namelist())!=1: raise ValueError(path)
        payload=z.read(z.namelist()[0]).decode('utf-8-sig')
    bars={}
    last=-1
    for r in csv.DictReader(io.StringIO(payload)):
        bar,remainder=divmod(int(r['open_time'])-EPOCH_MS,5*MS)
        if remainder or not DEC<=bar<END or bar//288!=day or bar<=last: raise ValueError(path)
        last=bar
        q,taker,n=[float(r[k]) for k in ['quote_volume','taker_buy_quote_volume','count']]
        if not (0<=taker<=q+.05 and n>=0 and n.is_integer()): raise ValueError(path)
        bars[bar]=(q,taker,n)
    return bars


def fill(reference,value):
    q,taker,n=value
    if np.isfinite(reference[6:]).any(): return False
    if not np.isclose(q,reference[4],rtol=3e-5,atol=.05): return False
    reference[6:]=np.asarray([taker,n],dtype='float32')
    return True


def apply(symbols,t,refs):
    needed=defaultdict(list)
    for i in np.flatnonzero(t>=DEC):
        for j in range(3):
            bar=int(t[i])+j-2
            if not DEC<=bar<END: continue
            day=str(EPOCH+dt.timedelta(days=bar//288))
            needed[symbols[i],day].append((i,j,bar))
    files={}
    with MANIFEST.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            key=row['sym'],row['day']
            if key in files: raise ValueError(key)
            files[key]=row
    report=[]
    for key,target in sorted(needed.items()):
        row=files.get(key,{})
        sha=row.get('sha256','')
        source=read_daily(row) if sha and sha!='404' else {}
        patched=missing=0
        for i,j,bar in target:
            if bar in source: patched+=int(fill(refs[i,j],source[bar]))
            missing+=int(not np.isfinite(refs[i,j,6:]).all())
        report.append(dict(sym=key[0],date=key[1],sha256=sha,observations=len(target),
                           patched=patched,missing=missing))
    return report
