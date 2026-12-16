"""Independent alignment checks. Uses raw CSV rows, timestamps and Decimal endpoints only."""
from __future__ import annotations
import csv
import datetime as dt
from decimal import Decimal,InvalidOperation
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import pandas as pd

from download import ROOT,SOURCE,RAW,path,digest

CLOCK=dt.datetime(2024,7,1)
KEYS=['sym','t']
COLUMNS={'oi':'sum_open_interest','oi_value':'sum_open_interest_value',
         'top_pos':'sum_toptrader_long_short_ratio','top_acc':'count_toptrader_long_short_ratio',
         'all_acc':'count_long_short_ratio','taker_ratio':'sum_taker_long_short_vol_ratio'}
MOVES=['oi','top_pos','top_acc','all_acc']
LAGS={'15m':3,'1h':12,'4h':48}
TAGS=['init','train','valid','test','case']


def as_decimal(v):
    try:
        d=Decimal(v)
    except (ValueError,TypeError,InvalidOperation):
        return None
    return d if d.is_finite() and d>=0 else None


@lru_cache(maxsize=8)
def raw_file(sym,day):
    name=path(sym,day)
    if not name.is_file():
        return {}
    obs={}
    with zipfile.ZipFile(name) as ar:
        f=io.TextIOWrapper(ar.open(ar.namelist()[0]),encoding='utf-8-sig',newline='')
        for rec in csv.DictReader(f):
            k=dt.datetime.fromisoformat(rec['create_time'])
            if rec['symbol']!=sym or k.date().isoformat()!=day or k.second or k.microsecond or k.minute%5:
                continue
            if k not in obs:
                obs[k]=rec
            elif obs[k] is None or any(as_decimal(obs[k][col])!=as_decimal(rec[col]) for col in COLUMNS.values()):
                obs[k]=None
    return obs


def lookup(sym,stamp):
    rec=raw_file(sym,stamp.date().isoformat()).get(stamp)
    return None if rec is None else {k:as_decimal(rec[c]) for k,c in COLUMNS.items()}


def sample_indices(z):
    # Include midnight boundary cases, omitted data, plus a seeded unconditional sample.
    def choose(w,n):
        return w.sample(min(len(w),n),random_state=20261215).index.to_numpy()
    return np.unique(np.r_[choose(z,80),choose(z[z.oi.isna()],24),choose(z[z.oi_4h.isna()],24),
                           choose(z[z.t%288<13],18),choose(z[z.t%288==0],8)])


def verify_phase(x,tag):
    keys=x.loc[x.tag.eq(tag),KEYS].reset_index(drop=True)
    z=pd.read_parquet(ROOT/(tag+'.parquet'))
    pd.testing.assert_frame_equal(z[KEYS],keys,check_exact=True)
    assert z.sym.eq('FIGHTUSDT').eq(tag=='case').all()
    assert set(z)==set(KEYS+['oi_time','oi_tick','oi_age']+list(COLUMNS)+[k+'_'+j for k in MOVES for j in LAGS])
    time_ok=z.oi_time.notna()
    assert z.oi_tick.notna().eq(time_ok).all() and z.oi_age.notna().eq(time_ok).all()
    fine=z[time_ok]
    expected=CLOCK+pd.to_timedelta((fine.t-1)*5,unit='min')
    assert fine.oi_time.eq(expected).all() and fine.oi_tick.eq(fine.t-1).all() and fine.oi_age.eq(2).all()
    assert z.loc[~time_ok].drop(columns=KEYS).isna().all().all()
    checked=sample_indices(z)
    names=list(COLUMNS)+[k+'_'+j for k in MOVES for j in LAGS]
    wanted=[]
    for row in z.loc[checked].itertuples(index=False):
        source=CLOCK+dt.timedelta(minutes=(int(row.t)-1)*5)
        value=lookup(row.sym,source)
        if value is None:
            assert pd.isna(row.oi_tick)
            wanted.append([np.nan]*len(names))
            continue
        assert row.oi_time==source
        known=value.copy()
        for j,num in LAGS.items():
            baseline=lookup(row.sym,source-dt.timedelta(minutes=5*num))
            for k in MOVES:
                a=value[k]
                b=None if baseline is None else baseline[k]
                known[k+'_'+j]=a/b-1 if a is not None and b is not None and b>0 else None
        wanted.append([float(known[k]) if known[k] is not None else np.nan for k in names])
    np.testing.assert_allclose(z.loc[checked,names].to_numpy(),np.array(wanted),rtol=1e-12,atol=1e-12,equal_nan=True)
    print(tag,'keys',len(z),'exact clock',int(time_ok.sum()),'Decimal endpoint rows',len(checked),flush=True)
    return len(checked)


def run(tags):
    x=pd.read_parquet(SOURCE,columns=['sym','t','tag'])
    assert sha256(SOURCE.read_bytes()).hexdigest()==(ROOT/'cohort.sha256').read_text().split()[0]
    assert not x.duplicated(KEYS).any()
    tests={t:verify_phase(x,t) for t in tags}
    if list(tags)!=TAGS:
        return
    z=pd.read_parquet(ROOT/'aligned.parquet')
    pd.testing.assert_frame_equal(z[KEYS],x[KEYS],check_exact=True)
    for tag in TAGS:
        p=pd.read_parquet(ROOT/(tag+'.parquet'))
        pd.testing.assert_frame_equal(z.loc[x.tag.eq(tag)].reset_index(drop=True),p,check_exact=True)
    dates=pd.Timestamp(CLOCK)+pd.to_timedelta(x.t*5,unit='min')
    eligible=pd.DataFrame({'sym':x.sym,'date':dates.dt.strftime('%Y-%m-%d')})
    trigger=dates.dt.hour.eq(0)|(dates.dt.hour.eq(1)&dates.dt.minute.eq(0))
    extra=pd.DataFrame({'sym':x.sym[trigger],'date':(dates[trigger]-pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d')})
    expected=pd.concat([eligible,extra]).drop_duplicates()
    m=pd.read_csv(ROOT/'manifest.csv',dtype={'sha256':str})
    assert len(m)==len(expected)
    assert set(zip(m.sym,m.date))==set(zip(expected.sym,expected.date))
    q=pd.read_csv(ROOT/'quality.csv')
    assert len(q)==len(m) and set(zip(q.sym,q.date))==set(zip(m.sym,m.date))
    assert (q.observed<=288).all() and (m.sha256!='error').all()
    for item in m.itertuples(index=False):
        f=path(item.sym,item.date)
        if item.sha256=='404':
            assert not f.exists()
            continue
        body=f.read_bytes()
        assert len(body)==item.bytes and digest(body)==item.sha256
    proof=pd.read_csv(ROOT/'official.csv')
    proofs=m.merge(proof,on=['sym','date','sha256'],how='inner',validate='1:1')
    assert len(proofs)==len(proof)
    for item in proof.itertuples(index=False):
        f=path(item.sym,item.date)
        ref=(ROOT/'checksums'/(f.name+'.CHECKSUM')).read_text(encoding='ascii').split()[0]
        assert ref==item.sha256
    report=dict(rows=len(x),symbols=x.sym.nunique(),target_days=len(eligible.drop_duplicates()),
                total_days=len(m),archives_found=int(m.bytes.gt(0).sum()),bytes=int(m.bytes.sum()),
                official_hash_checks=len(proof),sampled=tests,
                per_field_missing={k:int(v) for k,v in z.isna().sum().items()})
    for field in ['rows','observed','missing_zip','off_grid','wrong_symbol','reordered','duplicates','conflict','negative_or_infinite']:
        report['raw_'+field]=int(q[field].sum())
    report['rows_with_clock']=int(z.oi_tick.notna().sum())
    months=dates.dt.strftime('%Y-%m')
    by=z[['oi','oi_15m','oi_1h','oi_4h','top_acc','top_pos','all_acc']].notna().groupby([x.tag,months]).sum()
    by.insert(0,'total',x.groupby([x.tag,months]).size())
    by.to_csv(ROOT/'monthly.csv',index_label=['tag','month'])
    (ROOT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    locks=['cohort.sha256','manifest.csv','quality.csv','official.csv','coverage.csv','monthly.csv','summary.json',
           'aligned.parquet','download.py','align.py','verify.py','official.py','test_align.py']
    locks += [tag+'.parquet' for tag in TAGS]
    (ROOT/'files.sha256').write_text(''.join(f'{digest((ROOT/f).read_bytes())} {f}\n' for f in locks),
                                      encoding='utf-8',newline='\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    run(sys.argv[1:] if len(sys.argv)>1 else TAGS)
