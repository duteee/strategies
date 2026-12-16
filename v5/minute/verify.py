"""Offline reconstruction using direct UTC datetime and the Python numeric parser."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import time
import zipfile
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from checksums import choose
from sample import ROOT, lookup

UTC=dt.timezone.utc
START=dt.datetime(2024,7,1,tzinfo=UTC)


def contents(name):
    raw=(ROOT/name).read_bytes()
    return list(csv.DictReader(io.StringIO(raw[:raw.rfind(b'\n')+1].decode('utf-8-sig'))))


def cohort():
    dates={(r['sym'],r['date']) for r in contents('../days.csv') if r['sample']=='True'}
    keys=pq.read_table(ROOT.parent/'events.parquet',columns=['sym','t'])
    pairs=[]
    for s,t in zip(keys['sym'].to_pylist(),keys['t'].to_pylist()):
        when=START+dt.timedelta(minutes=t*5)
        if (s,when.date().isoformat()) in dates: pairs.append((s,t))
    return pairs


def targets(pairs):
    mapping={(r['sym'],int(r['day'])):r['period'] for r in contents('mapping.csv')}
    result=defaultdict(dict)
    cutoffs=[]
    for i,(s,t) in enumerate(pairs):
        end=START+dt.timedelta(minutes=t*5+5)
        cutoffs.append(int(end.timestamp())*1000)
        for j in range(15):
            value=end-dt.timedelta(minutes=15-j)
            day=(value.date()-START.date()).days
            stamp=str(int(value.timestamp())*1000).encode()
            result[s,mapping[s,day]].setdefault(stamp,[]).append((i,j))
    return result,cutoffs


def parse(p,requests,data):
    wanted=set(requests)
    found=set()
    with zipfile.ZipFile(p) as z:
        content=z.read(z.namelist()[0])
    for line in content.splitlines():
        digits=line[:13]
        if digits not in wanted: continue
        cols=line.split(b',')
        stamp=int(cols[0])
        op,hi,lo,cl,vol=map(float,cols[1:6])
        quote,n,tb,tq=map(float,cols[7:11])
        valid=(digits not in found and int(cols[6])+1==stamp+60000 and
               0<lo<=min(op,cl)<=max(op,cl)<=hi and
               n.is_integer() and n>=1 and 0<=tb<=vol and 0<=tq<=quote and
               quote>0 and vol>0 and lo*.9999<=quote/vol<=hi*1.0001)
        found.add(digits)
        for i,j in requests[digits]:
            data[i,j]=(op,hi,lo,cl,vol,quote,n,tq) if valid else np.nan


def collect(pairs,watch):
    groups,asof=targets(pairs)
    data=np.full((len(pairs),15,8),np.nan)
    n=0
    while groups:
        for r in contents('manifest.csv'):
            key=r['sym'],r['period']
            if key not in groups: continue
            req=groups.pop(key)
            if r['status'] in ('ok','cached'): parse(lookup(*key),req,data)
            elif r['status']!='missing': raise ValueError(r)
            n+=1
            if n%1000==0: print('reconstructed',n,flush=True)
        if groups:
            if not watch: raise RuntimeError(f'{len(groups)} outstanding archives')
            time.sleep(9)
    return data,asof


def manual(x):
    o,h,l,c,v,q,n,b=map(list,zip(*x.tolist()))
    add=math.fsum
    log=math.log
    def imbalance(i,j=15):
        return (2*add(b[i:j])/add(q[i:j]))-1
    one=[2*z>y for z,y in zip(b,q)]
    streak=0
    for yes in reversed(one):
        if not yes: break
        streak+=1
    path=[o[0]]+c
    length=add(abs(log(y/z)) for y,z in zip(path[1:],path))
    move=log(path[-1]/path[0])
    span=max(h)-min(l)
    return dict(
        m_imb1=imbalance(14),m_imb3=imbalance(12),m_imb5=imbalance(10),m_imb15=imbalance(0),
        m_imb_delta=imbalance(10)-imbalance(0,10),
        m_buy_share=sum(one)/15,m_buy_streak=streak,
        m_trade_rate=math.log1p(add(n)/15),m_ticket=math.log1p(add(q)/add(n)),
        m_ticket_delta=log(add(q[10:])*add(n[:10])/(add(q[:10])*add(n[10:]))),
        m_hhi=add(y*y for y in q)/(add(q)**2),
        m_tail_share=add(q[12:])/add(q),m_tail_ret=log(c[14])-log(c[11]),
        m_absorb=imbalance(0)-((c[-1]-o[0])/span if span else 0),
        m_tail_gap=c[-1]*add(v[10:])/add(q[10:])-1,
        m_tail_accel=log(c[-1]/c[9])-log(c[9]/o[0])/2,
        m_efficiency=move/length if length else 0,
        m_density_delta=log((add(n[12:])/3)/(add(n[:12])/12)))


def check_vendor():
    quality={(r['sym'],r['period']):r for r in contents('archive_quality.csv')}
    supplier={(r['sym'],r['period']):r for r in contents('vendor.csv')}
    if set(choose())!=set(supplier): raise ValueError('Incomplete vendor sample')
    for k,x in supplier.items():
        r=quality[k]
        if x['url']!=r['url']+'.CHECKSUM' or x['sha256']!=r['sha256']:
            raise ValueError(f'Supplier checksum discrepancy {k}')
    return len(supplier)


def verify(watch):
    keys=cohort()
    data,end=collect(keys,watch)
    while watch and not (ROOT/'summary.json').exists(): time.sleep(2)
    ref=json.loads((ROOT/'summary.json').read_text(encoding='utf8'))
    out=ROOT/'features.parquet'
    for k,path in [('output',out),('events',ROOT.parent/'events.parquet'),('days',ROOT.parent/'days.csv')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=ref[k+'_sha256']:
            raise ValueError('Changed '+k)
    z=pq.read_table(out)
    observed=list(zip(z['sym'].to_pylist(),z['t'].to_pylist()))
    if observed!=keys or len(set(keys))!=len(keys):
        raise ValueError('Order, key or duplication mismatch')
    index={key:i for i,key in enumerate(keys)}
    veto=contents('disagreements.csv')
    for r in veto:
        k=(r['sym'],int(r['t']))
        point=(int(r['bar'])-k[1]+2)*5
        data[index[k],point:point+5]=np.nan
    valid=np.isfinite(data).all(2)
    good=valid.all(1)
    if not np.array_equal(z['m_n'].to_numpy(),valid.sum(1)):
        raise ValueError('Valid minute count')
    if z['m_asof'].to_pylist()!=[v if ok else None for v,ok in zip(end,valid[:,-1])]:
        raise ValueError('Invalid as-of timestamp')
    by_name=defaultdict(list)
    for i in np.flatnonzero(good):
        for name,value in manual(data[i]).items(): by_name[name].append(value)
    if set(z.column_names)!={'sym','t','m_asof','m_n',*by_name}: raise ValueError('Feature schema')
    residuals={}
    for name,sequence in by_name.items():
        values=z[name].to_numpy()
        if not np.isnan(values[~good]).all(): raise ValueError('Leaking incomplete window')
        y=values[good]
        np.testing.assert_allclose(y,sequence,rtol=2e-6,atol=2e-7)
        residuals[name]=float(np.abs(y-sequence).max(initial=0))
    report=dict(keys=len(keys),key_order_exact=True,asof_exact=True,
                complete_recomputed=int(good.sum()),incomplete_masked=int((~good).sum()),
                v4_veto_windows_applied=len(veto),vendor_sha256_matches=check_vendor(),
                max_abs_errors=residuals,features_sha256=ref['output_sha256'])
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--watch',action='store_true')
    verify(args.parse_args().watch)
