"""V5 microstructure cohort and data sources."""
import csv, datetime as dt
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parent
HOME = ROOT.parents[1]
RAW = ROOT/'raw'
EVENTS = ROOT.parent/'events.parquet'
DAYS = ROOT.parent/'days.csv'
EPOCH = dt.date(2024, 7, 1)

def selected():
    pairs=set()
    with DAYS.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            s,d=r['sym'],int(r['day'])
            if not (s.isalnum() and s.endswith('USDT')): raise ValueError(s)
            if r['date']!=str(EPOCH+dt.timedelta(days=d)): raise ValueError(r)
            if r['sample'] not in ['True','False']: raise ValueError(r)
            if r['sample']=='True': pairs.add((s,d))
    rows=[]
    for group in pq.ParquetFile(EVENTS).iter_batches(columns=['sym','t','stage']):
        for s,t,st in zip(*[c.to_pylist() for c in group.columns]):
            if (s,t//288) in pairs: rows.append((s,t,st))
    if pairs!={(s,t//288) for s,t,stage in rows}: raise ValueError('date mismatch')
    return rows

def lookup(sym,period):
    base=RAW/f'{sym}-{period}.zip'
    if base.exists(): return base
    if len(period)==7:
        cached=HOME/'cache'/'public'/'1m'/base.name
        if cached.exists(): return cached
    else:
        for v in ('v4','v3','v2'):
            cached=HOME/v/'minutes'/'raw'/f'{sym}-1m-{period}.zip'
            if cached.exists(): return cached
    return base

def plan(rows):
    main={(s,t//288) for s,t,_ in rows}
    previous={(s,t//288-1) for s,t,_ in rows if t%288<2} - main
    physical={}
    mapping={}
    for s,d in sorted(main|previous,key=lambda k:(k[1],k[0])):
        day=str(EPOCH+dt.timedelta(days=d))
        period=day[:7] if lookup(s,day[:7]).exists() else day
        extra=int((s,d) in previous)
        physical[s,period]=min(extra,physical.get((s,period),1))
        mapping[s,d]=(period,extra)
    return [(s,p,k) for (s,p),k in physical.items()], mapping
