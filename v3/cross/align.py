"""Rebuild delayed public cross-venue features. No strategy labels or profits."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from fetch import HERE, COHORT, CACHE, EPOCH, STEP, STARTCASE, ENDCASE, windows

V2=HERE.parents[1]/'v2'/'data'
OFFSETS={'init':0,'train':52992-2016,'valid':105120-2016,'test':158112-2016}
FEATURES=['x_basis','x_z12','x_z288','x_lead12','x_vol12','x_share12','x_lagcorr','x_byret12']
COLUMNS=[*FEATURES, 'x_coverage']
CASE='FIGHTUSDT'


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read_bybit(sym, manifest):
    """Load all requested buckets, including missing observations."""
    mask=np.zeros(ENDCASE,dtype=bool)
    for a,b in manifest[['start','stop']].itertuples(index=False,name=None):
        mask[a:b]=True
    idx=np.flatnonzero(mask)
    full=np.full((len(idx),6),np.nan)
    for r in manifest.itertuples(index=False):
        path=CACHE/f'{sym}_{r.start}_{r.stop}.json.gz'
        content=gzip.decompress(path.read_bytes())
        assert sha256(content).hexdigest()==r.sha256, path
        obj=json.loads(content)
        assert obj['retCode']==r.code and obj['time']==r.server_ms
        if r.code==10001:
            assert r.n==0 and 'symbol is invalid' in obj['retMsg'].lower()
            continue
        assert r.code==0
        result=obj['result']
        assert result['category']=='linear' and result['symbol']==sym
        assert len(result['list'])==r.n
        if not r.n:
            continue
        raw=np.asarray(result['list'],dtype=np.float64)
        assert raw.shape==(r.n,7) and np.isfinite(raw).all()
        stamp=raw[:,0].astype('int64')
        offset=stamp-EPOCH
        assert (offset%STEP==0).all() and (stamp[:-1]>stamp[1:]).all()
        assert stamp[0]+STEP<=r.server_ms
        t=offset//STEP
        assert t[0]<r.stop and t[-1]>=r.start
        loc=idx.searchsorted(t)
        assert (idx[loc]==t).all()
        dup=np.isfinite(full[loc,0])
        if dup.any():
            np.testing.assert_array_equal(full[loc[dup]],raw[dup,1:],err_msg=str(path))
        full[loc]=raw[:,1:]
    # Gross OHLC or turnover violations must never be silently corrected.
    ok=np.isfinite(full[:,0])
    if ok.any():
        op,hi,lo,cl,volume,q=full[ok].T
        assert (lo>0).all() and (volume>=0).all() and (q>=0).all(),sym
        assert ((lo<=np.minimum(op,cl))&(hi>=np.maximum(op,cl))).all(),sym
    return idx,full


def factors(b,y):
    """Rows are observations, not signal times. The caller selects j=t-1."""
    c,q=b.T
    py,qy=y.T
    with np.errstate(divide='ignore',invalid='ignore'):
        ratio=pd.Series(c/py).replace([np.inf,-np.inf],np.nan)
        rbin=pd.Series(np.log(c))
        rby=pd.Series(np.log(py))
    valid_marks=pd.Series((c>0)&(py>0)&(q>=0)&(qy>=0)&np.isfinite(c+py+q+qy))
    continuous=valid_marks.rolling(289).sum().eq(289)
    liquid=pd.Series((q>0)&(qy>0)).rolling(12).sum().eq(12)
    scale=ratio.between(2/3,1.5).rolling(289).sum().eq(289)
    prior=ratio.shift(1).rolling(288).median()
    compatible=scale & prior.between(.95,1.05)
    f=pd.DataFrame({'x_basis':ratio-1})
    for n in [12,288]:
        reference=f.x_basis.shift(1).rolling(n)
        sd=reference.std(ddof=0)
        f[f'x_z{n}']=(f.x_basis-reference.mean())/sd.where(sd>0)
    f['x_byret12']=rby.diff(12)
    f['x_lead12']=f.x_byret12-rbin.diff(12)
    turn_b=pd.Series(q).rolling(12).sum()
    turn_y=pd.Series(qy).rolling(12).sum()
    with np.errstate(divide='ignore',invalid='ignore'):
        f['x_vol12']=np.log(turn_y/turn_b)
        f['x_share12']=turn_y/(turn_y+turn_b)
    rb,ry=rbin.diff(),rby.diff()
    # 287 adjacent pairs from the last 288 complete five-minute returns.
    f['x_lagcorr']=ry.shift(1).rolling(287).corr(rb)-rb.shift(1).rolling(287).corr(ry)
    finite=np.isfinite(f[FEATURES]).all(axis=1) & f.x_lagcorr.abs().le(2.000001)
    f['quality']=np.select(
        [~np.isfinite(py),~continuous,~liquid,~compatible,~finite],
        ['bybit_missing','incomplete_289','inactive_12','unit_mismatch','undefined'],
        'ok')
    ok=f.quality.eq('ok')
    f.loc[~ok,FEATURES]=np.nan
    f['x_coverage']=ok.astype('int8')
    return f


def marks(tag,sym,idx,quality):
    panel='test' if tag=='case' else tag
    file=V2/panel/(sym+'.npy')
    key=quality[panel].loc[sym,'sha256']
    assert digest(file)==key, file
    a=np.load(file,mmap_mode='r')
    pos=idx-OFFSETS[panel]
    assert len(pos)>0 and pos[0]>=0 and pos[-1]<len(a)
    return np.column_stack([a[pos,3],a[pos,4]]).astype(float),key


def point_panel(tag,sym,t,idx,all_bybit,quality):
    left=idx.searchsorted(t.min()-289)
    right=idx.searchsorted(t.max())
    by=all_bybit[left:right][:,[3,5]]
    obs=idx[left:right]
    j=obs.searchsorted(t-1)
    assert (j>=288).all() and (obs[j]==t-1).all() and (obs[j-288]==t-289).all()
    b,sha=marks(tag,sym,obs,quality)
    frame=factors(b,by).iloc[j].copy()
    frame['sym']=sym
    frame['t']=t
    frame['tag']=tag
    frame['binance_sha256']=sha
    return frame


def catalog(item,sym):
    if item is None:
        return 'no_current_listing'
    if (item['contractType']=='LinearPerpetual' and item['baseCoin']+'USDT'==sym
        and item['quoteCoin']==item['settleCoin']=='USDT'):
        return 'active_exact'
    return 'spec_conflict'


def run(target='all'):
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert digest(HERE/'design.md')==(HERE/'design.sha256').read_text().strip().lower()
    begin=time.monotonic()
    group=pd.read_parquet(COHORT,columns=['sym','t','tag'])
    assert not group.duplicated(['sym','t']).any()
    assert (group.sym.eq(CASE)==group.tag.eq('case')).all()
    manifest=pd.read_csv(HERE/'manifest.csv',keep_default_na=False)
    planned=pd.read_csv(HERE/'requests.csv')
    assert not manifest.duplicated(['sym','start','stop']).any()
    if target=='development':
        group=group[group.tag.isin(['init','train'])].reset_index(drop=True)
        manifest=manifest[(manifest.start<105120)&manifest.sym.isin(group.sym)]
        planned=planned[(planned.start<105120)&planned.sym.isin(group.sym)]
    if target=='case':
        group=group[group.tag.eq('case')].reset_index(drop=True)
        manifest=manifest[manifest.sym.eq(CASE)]
        planned=planned[planned.sym.eq(CASE)]
    if target=='all':
        assert list(planned.itertuples(index=False,name=None))==windows(group)
    assert set(group.sym)==set(planned.sym)
    assert manifest.code.isin([0,10001]).all()
    sort=['sym','start','stop']
    pd.testing.assert_frame_equal(planned.sort_values(sort).reset_index(drop=True),
                                  manifest[sort].sort_values(sort).reset_index(drop=True))
    meta=json.loads((HERE/'instruments.json').read_bytes())
    assert not meta['result']['nextPageCursor'] and meta['retCode']==0
    listed={r['symbol']:r for r in meta['result']['list']}
    quality={tag:pd.read_csv(V2/tag/'quality.csv').set_index('sym') for tag in OFFSETS}
    frames=[]
    mappings=[]
    data={s:d for s,d in manifest.groupby('sym',sort=False)}
    for k,(sym,x) in enumerate(group.groupby('sym',sort=True)):
        spec=catalog(listed.get(sym),sym)
        assert spec!='spec_conflict',sym
        index,all_rows=read_bybit(sym,data[sym])
        n_bars=int(np.isfinite(all_rows[:,0]).sum())
        mappings.append((sym,spec,len(data[sym]),len(index),n_bars,int((data[sym].code==10001).sum())))
        for tag,z in x.groupby('tag',sort=False):
            frame=point_panel(tag,sym,z.t.to_numpy(),index,all_rows,quality)
            frame.index=z.index
            frames.append(frame)
        if sym==CASE:
            full_case(index,all_rows,quality,frame)
        if (k+1)%100==0:
            print('symbols',k+1,'elapsed',round(time.monotonic()-begin,1),flush=True)
    out=pd.concat(frames).sort_index()
    pd.testing.assert_frame_equal(out[['sym','t','tag']],group,check_dtype=False)
    assert np.array_equal((out.x_coverage==1).to_numpy(),out[FEATURES].notna().all(axis=1).to_numpy())
    if target=='case':
        return
    if target=='development':
        out[['sym','t',*COLUMNS]].to_parquet(HERE/'development.parquet',index=False,compression='zstd')
        print(out.groupby(['tag','quality']).size(),flush=True)
        return
    if (HERE/'development.parquet').exists():
        frozen=pd.read_parquet(HERE/'development.parquet')
        pd.testing.assert_frame_equal(frozen,out.loc[out.tag.isin(['init','train']),['sym','t',*COLUMNS]].reset_index(drop=True),check_exact=True)
    mapping=pd.DataFrame(mappings,columns=['sym','contract','pages','requested','observed','invalid_pages'])
    mapping.to_csv(HERE/'symbols.csv',index=False)
    detail=out.groupby(['tag','sym','binance_sha256','quality']).size().rename('rows').reset_index()
    detail.to_csv(HERE/'quality.csv',index=False)
    by_tag=out.groupby(['tag','quality']).size().unstack(fill_value=0)
    cover=out.groupby('tag').agg(rows=('t','size'),symbols=('sym','nunique'),usable=('x_coverage','sum'))
    cover['matched']=out[out.x_coverage.eq(1)].groupby('tag').sym.nunique()
    cover['ratio']=cover.usable/cover.rows
    cover=cover.join(by_tag.drop(columns='ok'))
    cover.to_csv(HERE/'coverage.csv')
    print(cover.to_string(),flush=True)
    temp=HERE/'aligned.parquet.part'
    out[['sym','t',*COLUMNS]].to_parquet(temp,index=False,compression='zstd')
    temp.replace(HERE/'aligned.parquet')
    print('written',len(out),'in',round(time.monotonic()-begin,1),'seconds',flush=True)

def full_case(index,rows,quality,candidate):
    ts=np.arange(STARTCASE,ENDCASE)
    loc=index.searchsorted(ts)
    np.testing.assert_array_equal(index[loc],ts)
    assert np.isfinite(rows).all() and len(rows)==len(ts)+289
    b,_=marks('case',CASE,index,quality)
    assert np.isfinite(b).all()
    panel=pd.DataFrame(dict(
        sym=CASE,t=ts,open_utc=pd.to_datetime(EPOCH+ts*STEP,unit='ms',utc=True),
        binance_close=b[loc,0],binance_turnover=b[loc,1],
        bybit_open=rows[loc,0],bybit_high=rows[loc,1],bybit_low=rows[loc,2],
        bybit_close=rows[loc,3],bybit_quantity=rows[loc,4],bybit_turnover=rows[loc,5]))
    panel.to_parquet(HERE/'fight_prices.parquet',index=False,compression='zstd')
    feat=point_panel('case',CASE,ts,index,rows,quality)
    feat['observed_bar']=ts-1
    feat['is_candidate']=feat.t.isin(candidate.t)
    chosen=feat[feat.is_candidate].reset_index(drop=True)
    pd.testing.assert_frame_equal(chosen[['sym','t',*COLUMNS]],candidate[['sym','t',*COLUMNS]].reset_index(drop=True))
    feat[['sym','t','observed_bar','is_candidate',*COLUMNS]].to_parquet(
        HERE/'fight_features.parquet',index=False,compression='zstd')
    print('FIGHT',len(ts),'raw bars',int(feat.x_coverage.sum()),'valid',len(chosen),'candidates',
          int(chosen.x_coverage.sum()),'usable',flush=True)


if __name__=='__main__':
    mode='case' if '--case' in sys.argv else ('development' if '--development' in sys.argv else 'all')
    run(mode)
