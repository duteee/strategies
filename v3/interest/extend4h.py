"""Add exact four-hour endpoints missing only because the original request used 1h prior history."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import argparse
import json
import time
import numpy as np
import pandas as pd
import download
from download import ROOT,BASE,SOURCE,cohort,digest,tasks
from align import FIELDS,convert

EXTRA=ROOT/'raw4h'
VALUE=['oi','top_acc','top_pos','all_acc']
KEYS=['sym','t']
TAGS=['init','train','valid','test']


def day(d):
    return (BASE+pd.Timedelta(days=int(d))).strftime('%Y-%m-%d')


def scope():
    x=cohort()
    x['tag']=pd.read_parquet(SOURCE,columns=['tag']).tag
    assert digest(SOURCE.read_bytes())==(ROOT/'cohort.sha256').read_text().split()[0]
    current={(s,(pd.Timestamp(k)-BASE).days) for s,k in tasks(x)}
    y=x[x.t%288<49].copy()
    y['prev']=y.day-1
    y=y[[k not in current for k in zip(y.sym,y.prev)]].copy()
    unique=y[['tag','sym','prev']].drop_duplicates().sort_values(['prev','sym'])
    assert (y.t%288>=13).all() and len(y)==12139 and len(unique)==778
    assert set(y.tag)==set(TAGS) and (y.sym!='FIGHTUSDT').all()
    return y,unique


def fetch(workers=6):
    y,unique=scope()
    todo=[(s,day(d)) for s,d in unique[['sym','prev']].itertuples(index=False,name=None)]
    assert len(set(todo))==778
    origin=download.RAW
    try:
        download.RAW=EXTRA
        for s in unique.sym.unique():
            (EXTRA/s).mkdir(exist_ok=True,parents=True)
        rows=[]
        with ThreadPoolExecutor(workers) as pool:
            for k,r in enumerate(pool.map(download.download,todo),1):
                rows.append(r)
                if k in [76,211,416,778] or k%100==0:
                    frame=pd.DataFrame(rows,columns=['sym','date','bytes','sha256'])
                    frame.to_csv(ROOT/'manifest4h.tmp',index=False)
                    (ROOT/'manifest4h.tmp').replace(ROOT/'manifest4h.csv')
                    print(k,'archives',r[1],sum(v[2]==0 for v in rows),'unavailable',flush=True)
        assert not any(row[3]=='error' for row in rows)
    finally:
        download.RAW=origin



def read_source(sym,d,files,extra):
    if extra:
        f=EXTRA/sym/f'{sym}-metrics-{d}.zip'
    else:
        f=download.path(sym,d)
    checksum=files.loc[(sym,d),'sha256']
    if checksum=='404':
        return convert(sym,d,None)
    raw=f.read_bytes()
    assert digest(raw)==checksum
    return convert(sym,d,raw)


def patch(dev):
    y,unique=scope()
    if dev:
        y=y[y.tag!='test'].copy()
    prior=pd.read_csv(ROOT/'manifest4h.csv').set_index(['sym','date'])
    source=pd.read_csv(ROOT/'manifest.csv').set_index(['sym','date'])
    assert not set(prior.index).intersection(source.index)
    assert len(prior)>=416 if dev else len(prior)==778
    assert not prior.index.duplicated().any()
    cols=[FIELDS.index(k) for k in VALUE]
    rows=[]
    quality=[]
    for (sym,d),part in y.groupby(['sym','day']):
        current,_,_=read_source(sym,day(d),source,False)
        old,_,q=read_source(sym,day(d-1),prior,True)
        quality.append(q)
        ticks=part.t.to_numpy()
        assert ((ticks-1)//288==d).all() and ((ticks-49)//288==d-1).all()
        v=current[(ticks-1)%288][:,cols]
        p=old[(ticks-49)%288][:,cols]
        change=np.divide(v,p,out=np.full_like(v,np.nan),where=p>0)-1
        rows.append(pd.DataFrame({'sym':sym,'t':ticks,**{key+'_4h':change[:,i] for i,key in enumerate(VALUE)}}))
    z=pd.concat(rows,ignore_index=True).sort_values(['t','sym']).reset_index(drop=True)
    assert len(z)==len(y) and not z.duplicated(KEYS).any()
    assert set(zip(z.sym,z.t))==set(zip(y.sym,y.t))
    fields=[key+'_4h' for key in VALUE]
    for tag in y.tag.unique():
        file=ROOT/(tag+'.parquet')
        if file.exists():
            base=pd.read_parquet(file,columns=KEYS+fields)
            subset=base.merge(z[KEYS],how='inner',on=KEYS,validate='1:1')
            assert len(subset)==y.tag.eq(tag).sum() and subset[fields].isna().all().all()
    name='extra4h_dev' if dev else 'extra4h'
    if not dev and (ROOT/'extra4h_dev.parquet').exists():
        check=pd.read_parquet(ROOT/'extra4h_dev.parquet')
        pd.testing.assert_frame_equal(check,z.iloc[:len(check)],check_exact=True)
    z.to_parquet(ROOT/(name+'.tmp'),index=False,compression='zstd')
    (ROOT/(name+'.tmp')).replace(ROOT/(name+'.parquet'))
    table=pd.DataFrame(quality)
    table.to_csv(ROOT/(name+'_quality.csv'),index=False)
    print(name,len(z),'rows, valid by field',z[fields].notna().sum().to_dict(),flush=True)
    if not dev:
        assert len(table)==len(prior)
        items=['manifest4h.csv','extra4h.parquet','extra4h_quality.csv','extra4h_dev.parquet','extend4h.py',
               'cohort.sha256','align.py','download.py','manifest.csv']
        (ROOT/'extra4h.sha256').write_text(''.join(f'{digest((ROOT/v).read_bytes())} {v}\n' for v in items),
                                          encoding='utf-8',newline='\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['fetch','dev','full','all'],default='all')
    args=parser.parse_args()
    if args.stage in ('fetch','all'):
        fetch()
    if args.stage in ('dev','all'):
        patch(True)
    if args.stage in ('full','all'):
        patch(False)
