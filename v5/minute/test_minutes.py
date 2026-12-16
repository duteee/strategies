"""Offline tests for the sampled one-minute microstructure pipeline."""
from __future__ import annotations

import csv
import hashlib
import io
import math
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from build import FIELDS, ROOT, archive, audit
from signals import EPOCH_MS, MS, WINDOW, NAMES, aggregate, compute
from signals import factors, locate, validity, wanted


def constant():
    return np.tile([100.,101.,99.,100.,5.,500.,10.,3.,300.],(1,15,1))


def from_archive(minutes, header=True):
    temp=tempfile.TemporaryDirectory(dir=ROOT)
    path=Path(temp.name)/'sample.zip'
    buf=io.StringIO(newline='')
    w=csv.writer(buf)
    if header: w.writerow(FIELDS)
    for minute in minutes:
        stamp=EPOCH_MS+minute*MS
        w.writerow((stamp,100,101,99,100,5,stamp+MS-1,500,10,3,300,0))
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('DEMOUSDT-1m-2024-07-01.csv',buf.getvalue())
        crc=hex(z.infolist()[0].CRC)
    meta=dict(sym='DEMOUSDT',period='2024-07-01',bytes=path.stat().st_size,
              header=int(header),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),crc32=crc)
    return temp,path,meta


class Clock(unittest.TestCase):
    def test_negative_and_boundary(self):
        grid=wanted([-2,-1,0,1,2])
        self.assertEqual(grid[:,0].tolist(),[-20,-15,-10,-5,0])
        self.assertEqual(grid[:,-1].tolist(),[-6,-1,4,9,14])
        self.assertTrue(np.all(np.diff(grid,axis=1)==1))

    def test_midnight_join(self):
        grid=wanted([0])
        cube=np.full_like(constant(),np.nan)
        source=np.tile(constant()[0,0],(24,1))
        for starts in [np.arange(-10,0),np.arange(0,14)]:
            i,j,q=locate(starts,grid)
            cube[i,j]=source[q]
        count,asof,z=compute([0],cube)
        self.assertEqual(count.tolist(),[15])
        self.assertEqual(asof[0],EPOCH_MS+300_000)
        np.testing.assert_equal(z,factors(constant()))

    def test_future_never_enters(self):
        starts=np.arange(-1,40)
        grid=wanted([2])
        source=np.tile(constant()[0,0],(len(starts),1))
        def pull():
            i,j,q=locate(starts,grid)
            cube=np.full_like(constant(),np.nan)
            cube[i,j]=source[q]
            return compute([2],cube)[2]
        z=pull()
        source[starts>=15]*=10_000
        source[starts<0]*=1_000
        np.testing.assert_equal(z,pull())
        source[starts==14,8]=0
        self.assertFalse(np.array_equal(z,pull()))

    def test_missing_never_shifts(self):
        starts=np.delete(np.arange(25),8)
        i,j,q=locate(starts,wanted([2]))
        self.assertEqual(len(q),14)
        self.assertNotIn(8,j)
        self.assertEqual(starts[q[-1]],14)
        a=constant()
        a[:,8]=np.nan
        n,m,z=compute([2],a)
        self.assertEqual(n[0],14)
        self.assertFalse(m.mask[0])
        self.assertTrue(np.isnan(z).all())
        a[:,-1]=np.nan
        n,m,z=compute([2],a)
        self.assertEqual(n[0],13)
        self.assertTrue(m.mask[0])
        self.assertTrue(np.isnan(z).all())


class Statistics(unittest.TestCase):
    def test_constant(self):
        x=dict(zip(NAMES,factors(constant())[0]))
        self.assertEqual(len(x),18)
        for k in ('m_imb1','m_imb3','m_imb5','m_imb15','m_absorb'):
            self.assertAlmostEqual(x[k],.2,places=6)
        for k in ('m_imb_delta','m_ticket_delta','m_tail_ret','m_tail_gap',
                  'm_tail_accel','m_efficiency','m_density_delta'):
            self.assertAlmostEqual(x[k],0,places=6)
        self.assertEqual(x['m_buy_share'],1)
        self.assertEqual(x['m_buy_streak'],15)
        self.assertAlmostEqual(x['m_hhi'],1/15,places=7)
        self.assertAlmostEqual(x['m_tail_share'],.2,places=7)
        self.assertAlmostEqual(x['m_trade_rate'],math.log1p(10),places=6)
        self.assertAlmostEqual(x['m_ticket'],math.log1p(50),places=6)

    def test_weighting_and_streak(self):
        a=constant()
        a[0,-1,4:9]=[50.,5000.,100.,50.,5000.]
        a[0,-4,7:]=[0,0]
        x=dict(zip(NAMES,factors(a)[0]))
        self.assertEqual(x['m_imb1'],1)
        self.assertAlmostEqual(x['m_imb3'],(5000+200)/6000,places=6)
        self.assertEqual(x['m_buy_streak'],3)
        self.assertAlmostEqual(x['m_buy_share'],14/15,places=6)
        self.assertAlmostEqual(x['m_density_delta'],math.log(4),places=6)

    def test_small_range(self):
        a=constant()
        a[0,:,:4]=100
        x=dict(zip(NAMES,factors(a)[0]))
        self.assertEqual(x['m_efficiency'],0)
        self.assertAlmostEqual(x['m_absorb'],.2,places=6)

    def test_veto_conflict_only(self):
        a=constant()
        ref=aggregate(a.reshape(3,5,9)).reshape(1,3,8)
        ref[0,0,6:]=np.nan
        ref[0,1,7]=123
        wrong,stats=audit(['DEMOUSDT'],np.array([2]),a,ref)
        self.assertEqual(len(wrong),1)
        self.assertEqual(wrong[0]['bar'],1)
        self.assertEqual(stats[-1]['missing'],1)
        self.assertTrue(np.isnan(a[0,5:10]).all())
        self.assertTrue(np.isfinite(a[0,:5]).all())
        self.assertEqual(compute([2],a)[0][0],10)


class Quality(unittest.TestCase):
    def test_december_patch_never_overwrites(self):
        from december import fill
        ref=np.array([100,101,99,100,10000,100,np.nan,np.nan])
        self.assertFalse(fill(ref,(9800,4000,123)))
        self.assertTrue(fill(ref,(10000,5000,234)))
        self.assertFalse(fill(ref,(10000,3000,345)))
        self.assertEqual(list(ref[6:]),[5000,234])

    def test_classify_bad(self):
        a=constant()[0]
        a[0,4:]=0
        a[1,1]=98
        a[2,7]=6
        a[3,5]=1000
        a[4,3]=np.nan
        a[5,6]=1.2
        flags=validity(a)
        self.assertTrue(flags['inactive'][0] and flags['inactive'][5])
        self.assertTrue(flags['ohlc'][1])
        self.assertTrue(flags['taker'][2])
        self.assertTrue(flags['vwap'][3])
        self.assertTrue(flags['nonfinite'][4])

    def test_old_new_archive(self):
        for header in [False,True]:
            temp,p,r=from_archive([0,1,3,3,5],header)
            with temp:
                minute,val,info=archive(r,p)
                self.assertEqual(minute[0],0)
                self.assertEqual(info['rows'],5)
                self.assertEqual(info['duplicate'],2)
                self.assertEqual(info['gaps_interior'],2)
                self.assertTrue(np.isnan(val[2:4]).all())

    def test_corruption_and_out_of_range(self):
        tmp,p,r=from_archive([1,2])
        with tmp:
            r['sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'Changed local'):
                archive(r,p)
        tmp,p,r=from_archive([1,1440])
        with tmp:
            with self.assertRaisesRegex(ValueError,'out-of-range'):
                archive(r,p)


if __name__=='__main__':
    unittest.main(verbosity=2)
