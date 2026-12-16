"""Time isolation and independent formula tests, no PnL inputs."""
import gzip
import hashlib
import json
import unittest

import numpy as np
import pandas as pd

from align import (CASE, CACHE, COHORT, ENDCASE, EPOCH, FEATURES, HERE, OFFSETS,
                   STARTCASE, STEP, V2, catalog, factors)
from fetch import windows


def scalar(b,y):
    """Independent reference for the 289 observations strictly preceding t."""
    assert b.shape==y.shape==(289,2)
    if not (np.isfinite(b).all() and np.isfinite(y).all()):
        return None
    if not (np.all(b[:,0]>0) and np.all(y[:,0]>0)
            and np.all(b[:,1]>=0) and np.all(y[:,1]>=0)
            and np.all(b[-12:,1]>0) and np.all(y[-12:,1]>0)):
        return None
    ratio=b[:,0]/y[:,0]
    if min(ratio)<2/3 or max(ratio)>1.5 or not .95<=np.median(ratio[:-1])<=1.05:
        return None
    hist=ratio-1
    std=np.array([np.std(hist[-n-1:-1]) for n in (12,288)])
    if np.min(std)==0:
        return None
    z1,z2=(hist[-1]-np.array([hist[-n-1:-1].mean() for n in (12,288)]))/std
    by=np.log(y[-1,0]/y[-13,0])
    gap=by-np.log(b[-1,0]/b[-13,0])
    turn_b,turn_y=[np.sum(x[-12:,1]) for x in (b,y)]
    rb,ry=[np.log(x[1:,0]/x[:-1,0]) for x in (b,y)]
    corr=np.corrcoef(ry[:-1],rb[1:])[0,1]-np.corrcoef(rb[:-1],ry[1:])[0,1]
    return np.array([hist[-1],z1,z2,gap,np.log(turn_y/turn_b),
                    turn_y/(turn_y+turn_b),corr,by])


def fixture():
    rng=np.random.default_rng(20261215)
    y=np.exp(np.cumsum(.001*rng.standard_normal(700)))
    b=y*np.exp(.0001*rng.standard_normal(700))
    return np.c_[b,np.ones(len(y))], np.c_[y,2*np.ones(len(y))]


class Formulas(unittest.TestCase):
    def test_independent(self):
        b,y=fixture()
        f=factors(b,y)
        for t in (289,310,321,599,700):
            self.assertEqual(f.iloc[t-1].x_coverage,1)
            got=f[FEATURES].iloc[t-1].to_numpy()
            np.testing.assert_allclose(got,scalar(b[t-289:t],y[t-289:t]),atol=1e-11,rtol=1e-10)
            self.assertAlmostEqual(got[5],2/3)

    def test_no_signal_or_future_close(self):
        b,y=fixture()
        ref=factors(b,y)
        b[501:]=123456
        y[501:]=789
        pd.testing.assert_frame_equal(ref.iloc[:501],factors(b,y).iloc[:501],check_exact=True)

    def test_lag_sign(self):
        rng=np.random.default_rng(9)
        x=rng.normal(0,.001,600)
        y=np.c_[np.exp(x.cumsum()),np.ones(600)]
        b=np.c_[np.exp(np.roll(x,1).cumsum()),np.ones(600)]
        self.assertGreater(factors(b,y).x_lagcorr.iloc[-1],.75)
        self.assertLess(factors(y,b).x_lagcorr.iloc[-1],-.75)

    def test_missing_quote_and_unit_checks(self):
        b,y=fixture()
        for error in ('missing','turnover','multiplier','rebranding','flat'):
            a=y.copy()
            if error=='missing':a[-289,0]=np.nan
            if error=='turnover':a[-12,1]=0
            if error=='multiplier':a[:,0]*=1000
            if error=='rebranding':a[:,0]*=1.1
            if error=='flat':a[:,0]=b[:,0]
            row=factors(b,a).iloc[-1]
            self.assertEqual(row.x_coverage,0)
            self.assertTrue(row[FEATURES].isna().all())
        self.assertEqual(catalog(None,'DELISTEDUSDT'),'no_current_listing')
        metadata=dict(contractType='LinearPerpetual',baseCoin='ABC',quoteCoin='USDT',settleCoin='USDT')
        self.assertEqual(catalog(metadata,'1000ABCUSDT'),'spec_conflict')

    def test_paging_boundaries(self):
        tt=[290,1001,1002,1003,1713,1714,4001]
        jobs=windows(pd.DataFrame(dict(sym='TESTUSDT',t=tt)))
        self.assertTrue(all(0<b-a<=1000 for _,a,b in jobs))
        for t in tt:
            self.assertTrue(any(a<=t-289 and b>=t for _,a,b in jobs))


class Cases(unittest.TestCase):
    def test_complete_case(self):
        keys=pd.read_parquet(COHORT,columns=['sym','t','tag'])
        y=pd.read_parquet(HERE/'fight_prices.parquet')
        a=pd.read_parquet(HERE/'fight_features.parquet')
        np.testing.assert_array_equal(y.t,np.arange(STARTCASE,ENDCASE))
        np.testing.assert_array_equal(a.t-1,a.observed_bar)
        np.testing.assert_array_equal(a.t[a.is_candidate],keys.t[keys.sym==CASE])
        self.assertEqual(len(a),4608)
        for t in range(STARTCASE+289,ENDCASE,127):
            past=y[y.t.between(t-289,t-1)]
            v=scalar(past[['binance_close','binance_turnover']].to_numpy(),
                     past[['bybit_close','bybit_turnover']].to_numpy())
            if v is not None:
                np.testing.assert_allclose(v,a[FEATURES].iloc[t-STARTCASE],atol=1e-10,rtol=1e-9)


class WholePanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table=pd.read_parquet(HERE/'aligned.parquet')
        cls.population=pd.read_parquet(COHORT,columns=['sym','t','tag'])

    def test_key_set(self):
        a=self.table
        pd.testing.assert_frame_equal(a[['sym','t']],self.population[['sym','t']])
        self.assertFalse(a.duplicated(['sym','t']).any())
        self.assertTrue(a.x_coverage.isin([0,1]).all())
        self.assertTrue(a.loc[a.x_coverage==0,FEATURES].isna().all().all())
        self.assertTrue(np.isfinite(a.loc[a.x_coverage==1,FEATURES]).all().all())
        mask=self.population.tag.isin(['init','train'])
        if (HERE/'development.parquet').exists():
            pd.testing.assert_frame_equal(a[mask].reset_index(drop=True),pd.read_parquet(HERE/'development.parquet'),check_exact=True)

    def test_each_symbol_and_phase_from_original_page(self):
        pages={s:g for s,g in pd.read_csv(HERE/'manifest.csv').groupby('sym')}
        # One deterministic index from every symbol/phase with and without
        # coverage, including ended symbols, missing quotes and the case.
        groups=self.population.assign(covered=self.table.x_coverage).groupby(['sym','tag','covered'])
        values=self.table[FEATURES].to_numpy()
        for (sym,tag,covered),grp in groups:
            pos=grp.index[len(grp)//2]
            t=int(self.table.t[pos])
            pageset=pages[sym]
            row=pageset[(pageset.start<=t-289)&(pageset.stop>=t)].iloc[0]
            raw=gzip.decompress((CACHE/f'{sym}_{row.start}_{row.stop}.json.gz').read_bytes())
            self.assertEqual(hashlib.sha256(raw).hexdigest(),row.sha256)
            js=json.loads(raw)
            y=np.full((289,2),np.nan)
            for bar in js['result'].get('list',[]):
                k=(int(bar[0])-EPOCH)//STEP
                if t-289<=k<t:
                    y[k-(t-289)]=float(bar[4]),float(bar[6])
            panel='test' if tag=='case' else tag
            k=t-OFFSETS[panel]
            b=np.load(V2/panel/(sym+'.npy'),mmap_mode='r')[k-289:k][:,[3,4]].astype(float)
            expected=scalar(b,y)
            self.assertEqual(covered,int(expected is not None),msg=(sym,tag,t))
            if covered:
                np.testing.assert_allclose(values[pos],expected,rtol=1e-7,
                                           atol=2e-8,err_msg=str((sym,tag,t)))
        print('Independent raw-page checks',len(groups))


if __name__=='__main__':unittest.main()
