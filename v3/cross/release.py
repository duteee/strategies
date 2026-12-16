"""Seal the observed release after testing, or verify it without a network."""
from pathlib import Path
from hashlib import sha256
import gzip
import os
import sys

import pandas as pd

from align import HERE, CACHE, COHORT, V2, OFFSETS, digest


FILES=['design.md','design.sha256','fetch.py','align.py','test_alignment.py','release.py',
       'probe.py','availability.json','instruments.json','requests.csv','manifest.csv','quality.csv','coverage.csv','symbols.csv',
       'development.parquet','aligned.parquet','fight_features.parquet','fight_prices.parquet']
LOCK=HERE/'release.sha256'


def inventory():
    paths=[COHORT]+[V2/tag/'quality.csv' for tag in OFFSETS]+[HERE/p for p in FILES]
    return ''.join(f'{digest(p)}  {Path(os.path.relpath(p,HERE)).as_posix()}\n' for p in paths)


def verify():
    if not __debug__:
        raise RuntimeError('Assertions required')
    if LOCK.read_text(encoding='utf-8')!=inventory():
        raise RuntimeError('File version changed')
    m=pd.read_csv(HERE/'manifest.csv')
    assert m.code.isin([0,10001]).all()
    assert len(m)==len(set((r.sym,r.start,r.stop) for r in m.itertuples(index=False)))
    for r in m.itertuples(index=False):
        file=CACHE/f'{r.sym}_{r.start}_{r.stop}.json.gz'
        if sha256(gzip.decompress(file.read_bytes())).hexdigest()!=r.sha256:
            raise ValueError(file)
    panel=pd.read_csv(HERE/'quality.csv').drop_duplicates(['tag','sym'])
    for r in panel.itertuples(index=False):
        tag='test' if r.tag=='case' else r.tag
        f=V2/tag/(r.sym+'.npy')
        if digest(f)!=r.binance_sha256:raise ValueError(f)
    print('Verified release, original Bybit responses',len(m),'and Binance source panels',len(panel))


def describe():
    m=pd.read_csv(HERE/'manifest.csv')
    f=pd.read_csv(HERE/'symbols.csv')
    q=pd.read_csv(HERE/'quality.csv')
    cov=pd.read_csv(HERE/'coverage.csv').set_index('tag')
    t=pd.read_parquet(HERE/'fight_features.parquet')
    inactive=f[f.contract.eq('no_current_listing') & f.observed.gt(0)]
    print('pages',len(m),'invalid symbol',int((m.code==10001).sum()),'successful but empty',int((m.code.eq(0)&m.n.eq(0)).sum()))
    print('unique requests',f.requested.sum(),'distinct candles',f.observed.sum(),'symbols',f.observed.gt(0).sum())
    print('delisted or inactive with history',len(inactive),'quality rows',q[q.quality.eq('ok')].rows.sum())
    print('case bars',len(t),'coverage',t.x_coverage.sum(),'candidate bars',t.is_candidate.sum())
    print(cov.to_string())


if __name__=='__main__':
    if '--seal' in sys.argv:
        if LOCK.exists():
            raise RuntimeError('Already sealed')
        LOCK.write_text(inventory(),encoding='utf-8')
    verify()
    describe()
