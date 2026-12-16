"""Independent clock, isolation and schema tests using synthetic metrics."""
import unittest
import numpy as np
import pandas as pd
import io,zipfile
from align import BASE,FIELDS,RAW_FIELDS,LAGS,CHANGE,convert,expose,schedule
from download import tasks

S='DEMOUSDT'
D='2024-07-01'


def body(rows):
    buf=io.BytesIO()
    header=','.join(['create_time','symbol']+RAW_FIELDS)
    raw=header+'\n'+'\n'.join(','.join(map(str,r)) for r in rows)+'\n'
    with zipfile.ZipFile(buf,'w') as z:
        z.writestr(f'{S}-metrics-{D}.csv',raw)
    return buf.getvalue()


def row(hh,v=1.):
    return [D+' '+hh,S,v,v*2,v*3,v*4,v*5,v*6]


class TestAlign(unittest.TestCase):
    def test_ordering_and_field_identity(self):
        a,p,q=convert(S,D,body([row('00:10:00',2.),row('00:05:00')]))
        self.assertTrue(q['reordered'])
        self.assertTrue(p[2])
        self.assertFalse(p[0])
        np.testing.assert_array_equal(a[1],[1,2,3,4,5,6])
        self.assertEqual(dict(zip(FIELDS,a[2]))['top_pos'],8)
        self.assertEqual(dict(zip(FIELDS,a[2]))['top_acc'],6)

    def test_invalid_raw_cannot_displace_valid_time(self):
        raw=body([row('00:05:04',1),row('00:05:00',2),row('00:10:00',3),
                  row('00:10:00',4),row('00:15:00',5),row('00:15:00',5)])
        a,p,q=convert(S,D,raw)
        self.assertEqual((q['off_grid'],q['duplicates'],q['conflict']),(1,2,1))
        np.testing.assert_array_equal(p[:5],[False,True,False,True,False])
        self.assertTrue(np.isnan(a[2]).all())
        self.assertEqual(a[1,0],2)

    def test_missing_zip(self):
        a,p,q=convert(S,D,None)
        self.assertFalse(p.any())
        self.assertTrue(q['missing_zip'] and np.isnan(a).all())

    def test_lag_uses_t_minus_one(self):
        a=np.tile(np.arange(1,289,dtype=float)[:,None],(1,6))
        present=np.ones(len(a),bool)
        t=70
        x=pd.DataFrame({'sym':[S],'t':[t]})
        z=expose(x,a,present,np.array([t-1])).iloc[0]
        self.assertEqual(z.oi_tick,t-1)
        self.assertEqual(z.oi_age,2)
        self.assertEqual(z.oi_time,BASE+pd.Timedelta(minutes=5*(t-1)))
        self.assertEqual(z.oi,t)
        for k in CHANGE:
            for name,m in LAGS.items():
                self.assertAlmostEqual(z[k+'_'+name],t/(t-m)-1)

    def test_t_and_future_mutation(self):
        a=np.tile(np.arange(1,289,dtype=float)[:,None],(1,6))
        present=np.ones(len(a),bool)
        x=pd.DataFrame({'sym':[S],'t':[66]})
        left=expose(x,a,present,np.array([65]))
        a[66:]=9999.
        present[66:]=False
        right=expose(x,a,present,np.array([65]))
        pd.testing.assert_frame_equal(left,right,check_exact=True)

    def test_no_replacement_for_gap_or_zero_denominator(self):
        a=np.ones((288,6))
        a[40]=0
        a[41]=np.nan
        a[43]=np.nan
        present=np.ones(len(a),bool)
        present[43]=False
        x=pd.DataFrame({'sym':[S]*3,'t':[44,53,54]})
        z=expose(x,a,present,np.array([43,52,53]))
        self.assertTrue(z.oi_1h.isna().all())
        self.assertTrue(pd.isna(z.oi_tick[0]) and pd.isna(z.oi_time[0]) and pd.isna(z.oi[0]))
        self.assertTrue(np.isfinite(z.oi_15m[1:]).all())

    def test_limited_previous_day_requests(self):
        x=pd.DataFrame({'sym':[S,'LATEUSDT'],'t':[300,301],'day':[1,1]})
        jobs=tasks(x)
        self.assertIn((S,'2024-07-01'),jobs)
        self.assertNotIn(('LATEUSDT','2024-07-01'),jobs)
        self.assertEqual(set(jobs),set(schedule(x,jobs)))


if __name__=='__main__':
    unittest.main()
