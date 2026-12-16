"""Recheck all requested patch endpoints using raw text decimals and independent UTC key arithmetic."""
from pathlib import Path
import datetime as dt
from decimal import Decimal,InvalidOperation
from hashlib import sha256
import csv
import io
import zipfile
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
BASE=dt.datetime(2024,7,1)
MULT={'oi_4h':'sum_open_interest','top_acc_4h':'count_toptrader_long_short_ratio',
      'top_pos_4h':'sum_toptrader_long_short_ratio','all_acc_4h':'count_long_short_ratio'}
KEY=['sym','t']


def one(v):
    try:
        d=Decimal(v)
    except (ValueError,TypeError,InvalidOperation):
        return None
    return d if d.is_finite() and d>=0 else None


def obs(s,day,folder,manifest):
    day=day.strftime('%Y-%m-%d')
    file=folder/s/f'{s}-metrics-{day}.zip'
    code=manifest.loc[(s,day),'sha256']
    vals={}
    if code=='404':
        assert not file.exists()
        return vals
    b=file.read_bytes()
    assert sha256(b).hexdigest()==code
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        with io.TextIOWrapper(z.open(z.namelist()[0]),encoding='utf-8-sig',newline='') as handle:
            for r in csv.DictReader(handle):
                if r['symbol']!=s:
                    continue
                clock=dt.datetime.fromisoformat(r['create_time'])
                record=tuple(one(r[k]) for k in MULT.values())
                vals[clock]=record if clock not in vals or record==vals[clock] else None
    return vals


def main(dev):
    name='extra4h_dev' if dev else 'extra4h'
    patch=pd.read_parquet(ROOT/(name+'.parquet'))
    assert list(patch)==KEY+list(MULT) and not patch.duplicated(KEY).any()
    x=pd.read_parquet(ROOT.parent/'cohort.parquet',columns=KEY+['tag'])
    if dev:
        x=x[x.tag.isin(['init','train','valid'])]
    current=pd.read_csv(ROOT/'manifest.csv',dtype={'sha256':str}).set_index(['sym','date'])
    past=pd.read_csv(ROOT/'manifest4h.csv',dtype={'sha256':str}).set_index(['sym','date'])
    assert not set(current.index).intersection(past.index)
    clock=BASE+pd.to_timedelta(x.t*5,unit='min')
    possible=(clock-dt.timedelta(minutes=245)).dt.strftime('%Y-%m-%d')
    requested=pd.MultiIndex.from_arrays([x.sym,possible])
    need=x[~requested.isin(current.index)]
    assert len(need)==len(patch) and set(zip(need.sym,need.t))==set(zip(patch.sym,patch.t))
    z=patch.merge(x,on=KEY,how='left',validate='1:1')
    z['date']=(BASE+pd.to_timedelta(z.t*5,unit='min')).dt.floor('D')
    expected=np.full((len(z),4),np.nan)
    for (s,d),positions in z.groupby(['sym','date']).indices.items():
        today=obs(s,d,ROOT/'raw',current)
        before=obs(s,d-dt.timedelta(days=1),ROOT/'raw4h',past)
        for ix in positions:
            now=BASE+dt.timedelta(minutes=(int(z.t.iat[ix])-1)*5)
            a=today.get(now)
            b=before.get(now-dt.timedelta(hours=4))
            if a is not None and b is not None:
                expected[ix]=[float(v/u-1) if v is not None and u is not None and u>0 else np.nan
                              for v,u in zip(a,b)]
    real=z[list(MULT)].to_numpy()
    np.testing.assert_allclose(real,expected,equal_nan=True,atol=1e-12,rtol=1e-12)
    for tag,chunk in z.groupby('tag'):
        table=pd.read_parquet(ROOT/(tag+'.parquet'),columns=KEY+list(MULT))
        orig=table.merge(chunk[KEY],on=KEY,how='inner',validate='1:1')
        assert len(orig)==len(chunk) and orig[list(MULT)].isna().all().all()
    report=z[list(MULT)].notna().groupby(z.tag).sum()
    report.insert(0,'rows',z.groupby('tag').size())
    print(report.to_string())
    print(len(z),'windows checked. Max absolute difference',np.nanmax(np.abs(real-expected)))
    if not dev:
        for line in (ROOT/'extra4h.sha256').read_text(encoding='utf-8').splitlines():
            h,n=line.split(' ',1)
            assert sha256((ROOT/n).read_bytes()).hexdigest()==h
        report.to_csv(ROOT/'coverage4h.csv')


if __name__=='__main__':
    main('--dev' in sys.argv)
