"""Deterministic external checksum sample. No price, outcome or model is accessed."""
from __future__ import annotations

import csv
import hashlib
import re
import time

import requests

from sample import ROOT


def choose():
    by_month={}
    fixed=set()
    with (ROOT/'requests.csv').open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            s,p=row['sym'],row['period']
            if s=='FIGHTUSDT': fixed.add((s,p))
            rank=hashlib.sha256(('minute-v5|'+s+'|'+p).encode()).digest()
            old=by_month.get(p[:7])
            if old is None or old[0]>rank: by_month[p[:7]]=(rank,s,p)
    fixed.update((s,p) for _,s,p in by_month.values())
    return sorted(fixed,key=lambda k:(k[1],k[0]))


def checksum(http,s,p):
    folder='monthly' if len(p)==7 else 'daily'
    file=f'{s}-1m-{p}.zip'
    url=f'https://data.binance.vision/data/futures/um/{folder}/klines/{s}/1m/{file}.CHECKSUM'
    for i in range(4):
        try:
            response=http.get(url,timeout=(6,15))
            if response.status_code in (418,429,503):
                time.sleep(max(30,float(response.headers.get('Retry-After',30))))
            response.raise_for_status()
            raw=response.content.decode('utf8').strip()
            digest,name=raw.split(maxsplit=1)
            if name!=file or re.fullmatch('[0-9a-f]{64}',digest) is None:
                raise ValueError(raw)
            return [s,p,url,digest]
        except (requests.RequestException,ValueError):
            if i==3: raise
            time.sleep(2**i)


if __name__=='__main__':
    dest=ROOT/'vendor.csv'
    existing=set()
    if dest.exists():
        with dest.open(encoding='utf8',newline='') as f:
            existing={(x['sym'],x['period']) for x in csv.DictReader(f)}
    with dest.open('a',encoding='utf8',newline='') as f, requests.Session() as http:
        w=csv.writer(f)
        if f.tell()==0: w.writerow(['sym','period','url','sha256'])
        for i,(s,p) in enumerate(choose(),1):
            if (s,p) in existing: continue
            w.writerow(checksum(http,s,p))
            f.flush()
            print(i,s,p,flush=True)
            time.sleep(.3)
