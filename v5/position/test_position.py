"""Offline boundary tests. No account, labels, signals after the decision or profit data."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import io
import unittest
import zipfile

import numpy as np
import pandas as pd

import align as a
import source as src
import verify as independent


def packed(s,day,rows,header=None):
    body = io.BytesIO()
    with zipfile.ZipFile(body,'w') as z:
        text = [','.join(a.HEAD if header is None else header)]
        text += [','.join(map(str,r)) for r in rows]
        z.writestr(f'{s}-metrics-{day}.csv','\n'.join(text)+'\n')
    return body.getvalue()


def tick(time, qty=100, px=10, sym='XUSDT', ratios=(2.,3.,1.,0.8)):
    return (time,sym,qty,qty*px,*ratios)


def simulate(x,archives):
    manifest = [dict(sym=s,date=d,source='test',status='ok' if (s,d) in archives else '404')
                for s,d in a.tasks(x)]
    def read(r):
        s,d = r['sym'],r['date']
        data = packed(s,d,archives[s,d]) if (s,d) in archives else None
        return a.decode(s,d,data)
    data,stamp,quality = a.collect(x,manifest,read)
    return a.expose(x,data,stamp),quality


class TestPosition(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame({'sym':['XUSDT'],'t':[1]})
        self.raw = {
            ('XUSDT','2024-06-30'):[tick('2024-06-30 23:45:00',80,9,ratios=(1.,2.,1.,2.)),
                                  tick('2024-06-30 23:00:00',100,11),
                                  tick('2024-06-30 23:55:00',125,8)],
            ('XUSDT','2024-07-01'):[tick('2024-07-01 00:00:00')]}

    def test_strict_endpoint_math(self):
        result,quality = simulate(self.x,self.raw)
        r = result.iloc[0]
        self.assertEqual(r.o_asof,1719792000000)
        self.assertTrue(r.o_ok)
        self.assertAlmostEqual(r.o_oi5,-.2)
        self.assertAlmostEqual(r.o_oi15,.25)
        self.assertAlmostEqual(r.o_value15,1000/720-1)
        self.assertAlmostEqual(r.o_px15,10/9-1)
        self.assertAlmostEqual(r.o_top_acc15,1.)
        self.assertAlmostEqual(r.o_gap_pos_acc,np.log(1.5))
        self.assertAlmostEqual(r.o_gap_acc_all,np.log(2.))
        self.assertAlmostEqual(r.o_gap_pos_acc15,np.log(.75))
        self.assertAlmostEqual(r.o_build15,.25)
        self.assertAlmostEqual(r.o_cover5,.2)
        self.assertEqual((r.o_build5,r.o_cover15,r.o_build60,r.o_cover60),(0.,0.,0.,0.))
        self.assertEqual(sum(q['reordered'] for q in quality),1)

    def test_sample_date_uses_t_even_at_midnight(self):
        self.assertEqual(src.iso(-1),'2024-06-30')
        self.assertEqual(src.iso(0),'2024-07-01')
        self.assertEqual(src.iso(-1277),'2021-01-01')
        self.assertTrue(src.pick('FIGHTUSDT',-1))
        s = '币安人生USDT'
        for t in (-289,-288,-1,0,287,288):
            day = src.iso(t//288)
            self.assertEqual(src.pick(s,t//288),int(sha256((s+day).encode()).hexdigest(),16)%10==0)

    def test_zero_and_negative_ticks(self):
        x = pd.DataFrame({'sym':['XUSDT']*3,'t':[0,-1,1]})
        self.raw['XUSDT','2024-06-30'].append(tick('2024-06-30 23:50:00',250,9))
        result,_ = simulate(x,self.raw)
        np.testing.assert_equal(result.o_oi.to_numpy(),[125,250,100])
        np.testing.assert_equal(result.o_asof.to_numpy(),1719792000000+(x.t.to_numpy()-1)*300000)
        self.assertEqual(a.tasks(x.iloc[:1]),[('XUSDT','2024-06-30')])

    def test_not_shifted_by_future_data(self):
        first,_ = simulate(self.x,self.raw)
        self.raw['XUSDT','2024-07-01'].extend([tick('2024-07-01 00:05:00',999,123),
                                             tick('2024-07-01 00:10:00',10000,30)])
        second,_ = simulate(self.x,self.raw)
        pd.testing.assert_frame_equal(first,second,check_exact=True)

    def test_only_exact_and_same_symbol(self):
        x = pd.concat([self.x,pd.DataFrame({'sym':['YUSDT'],'t':[1]})],ignore_index=True)
        self.raw['XUSDT','2024-07-01'] = [tick('2024-07-01 00:00:00.000001'),
            tick('2024-07-01 00:00:00',sym='YUSDT'),tick('2024-07-01 00:00:01'),
            tick('2024-06-30 23:55:00'),tick('2024-07-02 00:00:00')]
        result,q = simulate(x,self.raw)
        self.assertTrue(result.o_asof.isna().all() and not result.o_ok.any())
        self.assertEqual(sum(r['wrong_symbol'] for r in q),1)
        self.assertEqual(sum(r['off_grid'] for r in q),4)
        self.assertTrue(result.o_build15.isna().all())

    def test_missing_day_and_missing_baseline_are_distinct(self):
        del self.raw['XUSDT','2024-06-30']
        r = simulate(self.x,self.raw)[0].iloc[0]
        self.assertEqual(r.o_oi,100)
        self.assertFalse(r.o_ok)
        self.assertTrue(np.isnan(r.o_oi15) and np.isnan(r.o_cover15))
        del self.raw['XUSDT','2024-07-01']
        frame,_ = simulate(self.x,self.raw)
        self.assertTrue(frame.o_asof.isna().all())
        self.assertTrue(frame.drop(columns=['sym','t','o_ok']).isna().all().all())

    def test_duplicates_conflicts_and_zero(self):
        cur = self.raw['XUSDT','2024-07-01']
        cur.append(cur[0])
        result,q = simulate(self.x,self.raw)
        self.assertTrue(result.o_ok.iat[0])
        self.assertEqual(q[-1]['duplicates'],1)
        cur.append(tick('2024-07-01 00:00:00',99))
        result,q = simulate(self.x,self.raw)
        self.assertTrue(pd.isna(result.o_asof.iat[0]))
        self.assertEqual(q[-1]['conflicts'],1)
        self.raw['XUSDT','2024-07-01'] = [tick('2024-07-01 00:00:00',0)]
        result,q = simulate(self.x,self.raw)
        self.assertFalse(result.o_ok.iat[0])
        self.assertEqual(q[-1]['zero_oi'],1)
        self.assertEqual(result.o_asof.iat[0],1719792000000)
        self.assertTrue(np.isnan(result.o_oi5.iat[0]))

    def test_bad_fields_and_nonpositive_log_inputs(self):
        self.raw['XUSDT','2024-07-01'] = [tick('2024-07-01 00:00:00',100,10,ratios=(-1.,0.,np.inf,''))]
        result,q = simulate(self.x,self.raw)
        self.assertTrue(result.o_ok.iat[0])
        self.assertEqual(q[-1]['bad_fields'],2)
        self.assertTrue(np.isnan(result.o_gap_pos_acc.iat[0]))
        self.assertTrue(np.isnan(result.o_taker.iat[0]))
        self.assertEqual(result.o_top_pos.iat[0],0)

    def test_archive_tampering_or_wrong_header(self):
        body = packed('XUSDT','2024-07-01',self.raw['XUSDT','2024-07-01'],a.HEAD[::-1])
        with self.assertRaises(ValueError):
            a.decode('XUSDT','2024-07-01',body)
        with patch.object(Path,'read_bytes',return_value=body), self.assertRaises(ValueError):
            a.unpack(dict(sym='XUSDT',date='2024-07-01',source='v5',status='ok',
                          sha256='0'*64,bytes=len(body),etag=''))

    def test_independent_check_detects_a_one_cell_change(self):
        frame = simulate(self.x,self.raw)[0]
        current = self.raw['XUSDT','2024-07-01'][0]
        earlier = self.raw['XUSDT','2024-06-30']
        observed = [[(1719792000000-lag*300000,r[2:]) for lag,r in
                     zip([0,1,3,12],[current,earlier[2],earlier[0],earlier[1]],strict=True)]]
        independent.compare(self.x,observed,frame)
        for field in ('o_asof','o_oi5','o_gap_pos_acc','o_cover5'):
            altered = frame.copy()
            altered[field] = altered[field]+1
            with self.assertRaises(AssertionError):
                independent.compare(self.x,observed,altered)

    def test_nullable_timestamp_round_trip(self):
        x = pd.DataFrame({'sym':['XUSDT','YUSDT'],'t':[1,1]})
        before,_ = simulate(x,self.raw)
        mem = io.BytesIO()
        before.to_parquet(mem,index=False,compression='zstd')
        mem.seek(0)
        after = pd.read_parquet(mem)
        pd.testing.assert_frame_equal(before,after,check_exact=True)
        self.assertTrue(pd.isna(after.o_asof.iat[1]))
        self.assertEqual(str(after.o_asof.dtype),'Int64')

    def test_real_v3_fight_archives(self):
        x = src.select()
        x = x[x.sym==a.CASE].reset_index(drop=True)
        cache = src.old_manifest()
        manifest = []
        for s,d in a.tasks(x):
            source,size,h = cache[s,d]
            manifest.append(dict(sym=s,date=d,source=source,status='ok',bytes=size,sha256=h,etag=''))
        self.assertTrue(len(manifest)>0)
        values,stamp,_ = a.collect(x,manifest)
        result = a.expose(x,values,stamp)
        self.assertEqual(len(result),len(x))
        self.assertTrue(result.o_asof.notna().all() and result.o_ok.all())
        self.assertTrue(((x.t+1)*src.STEP + src.EPOCH_MS-result.o_asof==600000).all())


if __name__=='__main__':
    unittest.main(verbosity=2)
