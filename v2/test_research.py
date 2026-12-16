"""Synthetic counterexamples and independent reconciliations. Run after the full replay."""
import json, unittest
import numpy as np
import pandas as pd

from data import (DATA, ROOT, OUT, CASE, WINDOWS, DAY, C, Q, RATE, MARK, VW, LATE, date, tick, bars,
                  start, settlements, sha)
from features import features, linear
import ledger as le
from inference import holm, near_overlap, sign_p, gate
from evaluate import LOCK,TRIALS
from choose import verify,decide
from universe_rules import grid
from snapshot import aggregate


def fake(n=900):
    a=np.full((n,9),np.nan)
    a[:,:7]=np.array([100.,101.,99.,100.,1e6,100.,100.])
    a[::48,RATE]=.001
    a[::48,MARK]=100
    return a


class Examples(unittest.TestCase):
    def test_empty_minute_not_a_trade(self):
        a=np.tile([3.,4.,2.,3.,12.,4.],(10,1))
        a[0]=[15.,15.,15.,15.,0.,0.]
        one=aggregate(a)
        np.testing.assert_allclose(one[0,:7],[3.,4.,2.,3.,48.,3.,3.])
        a[0,1]=np.nan
        self.assertTrue(np.isnan(aggregate(a)[0]).all())

    def test_funding_collision(self):
        k,r=settlements([3,3,7],[0,-.002,.001])
        np.testing.assert_array_equal(k,[3,7])
        np.testing.assert_allclose(r,[-.002,.001])
        with self.assertRaises(ValueError):
            settlements([8,8],[.001,.002])

    def test_extrapolate_line(self):
        hist=np.arange(24)[None,:]*.2
        slope,forecast=linear(hist)
        self.assertAlmostEqual(float(forecast[0]),4.8)
        self.assertAlmostEqual(float(slope[0]),4.8)

    def test_features_do_not_read_future(self):
        a=fake()
        x=100+np.arange(len(a))%40
        a[:,:4]=np.column_stack([x,x+1,x-1,x])
        a[614,RATE]=-.01
        b=fake()
        f=features(a,b,0,0,900)
        assert len(f)>50
        a[613:,:]=np.nan
        b[613:,C]=400.
        g=features(a,b,0,0,613)
        pd.testing.assert_frame_equal(f[f.t<613],g,check_exact=True)

    def test_entry_funding_excluded_exit_included(self):
        a=fake()
        a[96,MARK]=103.
        a[96,VW]=103.
        p,change,net=le.trade(a,fake(),48,48,2,1,False)
        self.assertAlmostEqual(p["funding"],-.206)
        self.assertAlmostEqual(p["pnl"],6.-.406-.206)
        self.assertAlmostEqual(change.sum(),p["pnl"])
        self.assertAlmostEqual(net.sum(),p["pnl"])
        short,*_=le.trade(a,fake(),48,48,2,-1,False)
        self.assertAlmostEqual(short["pnl"],p["opposite"])

    def test_exit_delay_and_reservation(self):
        a=fake()
        a[50,C]=125
        for shock,extra in ((False,0),(True,1)):
            z,change,_=le.trade(a,fake(),48,48,1,1,shock)
            self.assertTrue(z["early"])
            self.assertEqual(len(change),5+extra)
        x=pd.DataFrame(dict(sym=["X","X","Y"],t=[46,52,99],px=100.,amount=1e5,depth=2e5,vol288=.04))
        selected,s=le.plan(x,(0,150),48)
        self.assertEqual(len(selected),1)
        self.assertEqual(s["reserved"],1)
        self.assertEqual(s["boundary"],1)
        self.assertLessEqual(selected.qty.iloc[0]*100,500.)

    def test_no_fill_does_not_erase_bad_exit(self):
        a=fake()
        a[96,VW]=np.nan
        self.assertIsNone(le.trade(a,fake(),96,48,1,1,False))
        z,change,_=le.trade(a,fake(),48,48,1,1,False)
        self.assertTrue(z["bad_exit"])
        self.assertLessEqual(z["pnl"],-100)
        self.assertAlmostEqual(change.sum(),z["pnl"])
        a=fake()
        a[96,Q]=1
        z,*_=le.trade(a,fake(),48,48,1,-1,False)
        self.assertGreater(z["share"],1)
        self.assertLessEqual(z["pnl"],-100)

    def test_statistics_and_overlap(self):
        np.testing.assert_allclose(holm([.02,.06,.01,.4]),[.06,.12,.04,.4])
        self.assertEqual(sign_p([0,0],7),1.)
        self.assertAlmostEqual(sign_p([1,1,1],7,n=50000),1/8,delta=.01)
        a=pd.DataFrame({"sym":["A","B"],"side":[-1,1],"enter":[9,10]})
        b=a.copy()
        b.loc[0,"side"]=1
        self.assertEqual(near_overlap(a,b),.5)


class Inputs(unittest.TestCase):
    def test_lock_and_overlap(self):
        verify("design.sha256")
        self.assertEqual(sha(ROOT/"protocol.md"),(ROOT/"protocol.sha256").read_text().strip().lower())
        q=pd.read_csv(DATA/"test/quality.csv")
        self.assertEqual(q.mismatch.sum(),0)
        self.assertGreater(q.compared.sum(),11000000)

    def test_actual_prefix(self):
        for tag in ("valid","test"):
            df=pd.read_parquet(DATA/tag/"events.parquet",columns=["sym","t","px","residual","hour_amt","rate"])
            self.assertNotIn(CASE,set(df.sym))
            for r in df.iloc[len(df)//5::len(df)//3].itertuples():
                a=bars(tag,r.sym)
                i=r.t-start(tag)
                self.assertEqual(r.px,a[i,C])
                y=np.log(a[i-288:i:12,C].astype(float))
                pred=np.polyval(np.polyfit(np.arange(24),y,1),24)
                self.assertAlmostEqual(np.log(float(r.px))-pred,r.residual,places=6)
                self.assertAlmostEqual(a[i-11:i+1,Q].astype(float).sum()/r.hour_amt,1.,places=6)
                self.assertEqual(a[np.flatnonzero(np.isfinite(a[:i+1,RATE]))[-1],RATE],r.rate)

    def test_embargo(self):
        d=pd.read_csv(OUT/"model/folds.csv")
        self.assertEqual(len(d),14)
        self.assertTrue((pd.to_datetime(d.validation)-pd.to_datetime(d.label_end)>=pd.Timedelta(days=1)).all())
        self.assertEqual(d.validation.max(),"2026-01-01")


class Results(unittest.TestCase):
    def test_selection(self):
        verify(LOCK)
        v=pd.read_csv(OUT/"validation.csv")
        self.assertEqual(len(grid()),100)
        self.assertEqual(v.key.nunique(),len(grid()))
        pd.testing.assert_frame_equal(decide(v),pd.read_csv(OUT/"selected.csv"))
        a=pd.read_csv(OUT/"final.csv")
        self.assertEqual(len(a),8)
        np.testing.assert_allclose(a.holm,holm(a.raw))
        for r in a.itertuples():
            if r.passed:
                self.assertFalse(gate(r))
        self.assertEqual(a.loc[a.passed,"key"].tolist(),json.loads((OUT/"accepted.json").read_text()))

    def test_rebuild_from_order_log(self):
        table=pd.read_csv(OUT/"final.csv")
        for row in table.itertuples():
            p=TRIALS/"test"
            z=pd.read_parquet(p/f"{row.key}_trades.parquet")
            z2=pd.read_parquet(p/f"{row.key}_stress.parquet")
            orders=pd.read_parquet(p/f"{row.key}_orders.parquet")
            m=pd.read_parquet(p/f"{row.key}_5m.parquet")
            assert len(z)+orders.miss.sum()==len(orders)==len(z2)+orders.miss_stress.sum()
            assert len(m)==347*DAY and CASE not in set(z.sym)
            np.testing.assert_allclose(z.pnl,z.side*z.qty*(z.p1-z.p0)+z.funding-z.fees-z.penalty,atol=1e-8)
            self.assertAlmostEqual(row.ret,z.pnl.sum()/le.CASH)
            self.assertAlmostEqual(row.stress,z2.pnl.sum()/le.CASH)
            self.assertAlmostEqual(z.pnl.sum(),m.pnl.sum(),places=6)
            self.assertAlmostEqual(z2.pnl.sum(),m.stress_pnl.sum(),places=6)
            self.assertEqual(m.utc.iloc[-1],pd.Timestamp("2026-12-14"))
            for book,extra in ((z,0),(z2,1)):
                assert (book.enter==book.t+2+extra).all()
                for t in book.iloc[::max(1,len(book)//10)].itertuples():
                    a=bars("test",t.sym)
                    i,j=t.enter-start("test"),t.leave-start("test")
                    if t.bad_exit:
                        continue
                    assert t.p0==a[i,VW] and t.p1==a[j,VW]
                    f=a[i+1:j+1]
                    cash=np.nansum(f[:,RATE].astype(float)*f[:,MARK].astype(float))
                    self.assertAlmostEqual(-t.side*t.qty*cash,t.funding,places=6)


if __name__=="__main__":
    unittest.main()
