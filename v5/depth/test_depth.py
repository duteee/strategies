"""Synthetic microstructure and anti-lookahead tests. No machine-learning labels read."""
import unittest

import numpy as np
import pandas as pd

from align import asof, validated, transform, attach, COLUMNS, LEVEL, EMPTY, freshness, screened
from sources import EPOCH_MS, DAY


def one(time=1000,bids=30.,asks=10.,bid5=70.,ask5=30.):
    return np.array([time,bids,asks,bid5,ask5],dtype=float)


def levels(ts=200000):
    q=np.array([10.,11.,50.,60.])
    return np.column_stack([np.repeat(ts,4),LEVEL,q,q*np.array([99.,101.,97.,103.])])


def parse(x):
    return validated(x[:,0].astype(np.int64),x[:,1],x[:,2],x[:,3],0)


class DepthClocks(unittest.TestCase):
    def test_age_both_ends_and_future(self):
        t=np.array([180000,240000,240001,300000,300001])
        v=np.column_stack([t+100,t+200,t+300,t+400])
        result=asof(t,v,np.array([300000]))
        self.assertEqual(result[0,0],240000)
        result2=asof(t[:1],v[:1],np.array([300000,300001]))
        self.assertEqual(result2[0,0],180000)
        self.assertTrue(np.isnan(result2[1]).all())
        v[2:]*=10
        np.testing.assert_array_equal(asof(t,v,np.array([300000])),result)

    def test_selected_tick_before_cutoff_required(self):
        stamps=np.array([500000])
        x=asof(stamps,np.ones((1,4)),np.array([300000]))
        self.assertTrue(np.isnan(x).all())

    def test_strict_full_levels_and_no_splicing(self):
        x=np.vstack([levels(12000)[:2],levels(13000)[2:],levels(14000),levels(14000)[1]])
        ts,_,stats=parse(x)
        self.assertFalse(len(ts))
        self.assertEqual(stats["incomplete"],2)
        self.assertEqual(stats["duplicate"],1)

    def test_reverse_or_unordered_input_and_other_levels(self):
        x=np.vstack([levels(30000),levels(12000),[12000,.2,1.,100.],[30000,-.2,1.,100.]])
        ts,v,stats=parse(x[::-1])
        np.testing.assert_array_equal(ts,[12000,30000])
        self.assertEqual(stats["valid"],2)
        np.testing.assert_array_equal(v[0],levels()[:,3])

    def test_reject_crossed_negative_nonmonotone_and_wrong_day(self):
        groups=[levels(i*30000) for i in range(5)]
        groups[0][0,3]=1030.
        groups[1][1,3]=-20.
        groups[2][3,2]=1.
        groups[3][0,3]=np.nan
        x=np.vstack([*groups,levels(86400000),levels(-1)])
        ts,_,stats=parse(x)
        self.assertEqual(ts.tolist(),[120000])
        self.assertEqual(stats["outside_day"],8)
        self.assertGreaterEqual(stats["crossed"],1)

    def test_invalid_last_snapshot_can_fall_back_only_within_window(self):
        wrong=levels(230000)
        wrong[0,2]=-1.
        t,v,_=parse(np.vstack([levels(190000),wrong,levels(250000)]))
        z=asof(t,v,np.array([300000]))
        self.assertEqual(z[0,0],190000)

    def test_formulas_and_gaps(self):
        now=np.stack([one(),one(),one()*np.nan])
        old=np.stack([one(bids=10,asks=30),one()*np.nan,one()])
        z=transform(now,old,now)
        self.assertEqual(list(z),COLUMNS)
        self.assertAlmostEqual(z.d_bid_frac[0],3/7)
        self.assertAlmostEqual(z.d_ask_frac[0],1/3)
        self.assertAlmostEqual(z.d_slope[0],np.log(100/40)/np.log(5))
        self.assertAlmostEqual(z.d_imb1[0],.5)
        self.assertAlmostEqual(z.d_imb5[0],.4)
        self.assertAlmostEqual(z.d_imb_chg5[0],1.)
        self.assertAlmostEqual(z.d_bid_chg5[0],np.log(31/11))
        self.assertAlmostEqual(z.d_ask_chg5[0],np.log(11/31))
        self.assertTrue(pd.isna(z.d_bid_chg5[1]))
        self.assertEqual(z.d_imb_chg15[1],0.)
        self.assertTrue(z.iloc[2].isna().all())

    def test_negative_ticks_utc_midnight_and_order(self):
        bank={}
        for day,offset in (("2024-06-30",-DAY),("2024-07-01",0)):
            values=np.stack([one(EPOCH_MS+(k+offset+1)*300000-90000,
                                 bids=k+1,bid5=400.) for k in range(DAY)])
            bank[("X",day)]=np.column_stack([values,values[:,0],np.zeros(DAY)])
        t=np.array([2,-1,0,1])
        events=pd.DataFrame(dict(sym="X",t=t,stage=1))
        z,clocks=attach(events,bank)
        self.assertEqual(z.t.tolist(),t.tolist())
        self.assertEqual(z.d_bid1.tolist(),[3.,288.,1.,2.])
        self.assertTrue(z.d_ok.all())
        np.testing.assert_array_equal(clocks.asof15.to_numpy(),EPOCH_MS+(t-2)*300000-90000)
        self.assertAlmostEqual(z.d_bid_chg15[0],np.log(4/289))
        bank[("X","2024-06-30")]=EMPTY
        after,_=attach(events,bank)
        self.assertTrue(pd.isna(after.d_asof[1]))
        self.assertFalse(after.d_ok[1])
        self.assertTrue(after.d_bid_chg15.isna().all())
        self.assertTrue(after.d_imb_chg5.notna()[3])

    def test_frozen_side_history_only_and_no_prior_limit(self):
        ts=np.array([0,30000,60000,90000,120000,120001,150000,300001])
        qty=np.arange(len(ts)*4,dtype=float).reshape(-1,4)+1.
        qty[1:6,1]=200.
        flag=freshness(ts,qty,qty*100)
        np.testing.assert_array_equal(flag,[16,0,0,0,0,2,0,16])
        qty[6:]*=50.
        np.testing.assert_array_equal(freshness(ts,qty,qty*100)[:6],flag[:6])
        np.testing.assert_array_equal(freshness(ts[:6],qty[:6],qty[:6]*100),flag[:6])

    def test_no_reversion_to_older_quote_after_freeze(self):
        ts=np.array([180000,210000,240000])
        values=np.ones((3,4))
        checked=screened(ts,values,np.array([300000]),np.array([16,0,8]))
        self.assertTrue(np.isnan(checked[0,:5]).all())
        self.assertEqual(checked[0,5],240000)
        self.assertEqual(checked[0,6],8)

    def test_any_pair_change_counts_and_flags_are_level_specific(self):
        ts=np.arange(7)*30000
        q=np.ones((7,4))
        v=q*100
        v[:,1]+=np.arange(7)
        q[:,2]+=np.arange(7)
        status=freshness(ts,q,v)
        np.testing.assert_array_equal(status,[16,9,9,9,9,9,9])

    def test_frozen_history_does_not_erase_other_horizons(self):
        values=np.stack([one(EPOCH_MS+(k+1)*300000-90000) for k in range(DAY)])
        data=np.column_stack([values,values[:,0],np.zeros(DAY)])
        data[7,:5]=np.nan
        data[7,6]=2
        e=pd.DataFrame(dict(sym="X",t=[7,8,10],stage=4))
        z,c=attach(e,{("X","2024-07-01"):data})
        self.assertTrue(pd.isna(z.d_asof[0]))
        self.assertFalse(z.d_ok[0])
        self.assertTrue(z.loc[0,COLUMNS].isna().all())
        self.assertTrue(pd.isna(z.d_bid_chg5[1]) and pd.notna(z.d_bid_chg15[1]))
        self.assertTrue(pd.notna(z.d_bid_chg5[2]) and pd.isna(z.d_bid_chg15[2]))
        self.assertEqual((c.flag[0],c.flag5[1],c.flag15[2]),(2,2,2))


if __name__=="__main__":
    unittest.main(verbosity=2)
