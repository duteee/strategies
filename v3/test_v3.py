"""Adversarial time alignment examples, common-sample tests and cash reconciliations."""
import unittest
from unittest.mock import patch
import pandas as pd
from common import *
from panels import COLUMNS, FULL, NAMES, FOLDS, SOURCES
from flow import vectors
from learners import calibration, thin, continuation, transform, standard, next_state
from engine import schedule, execute, signals


def quotes(n):
    a=np.full((n,9),np.nan)
    a[:,:7]=[100,102,98,100,1e6,100,100]
    a[::48,7:9]=[.001,100.]
    return a


class Core(unittest.TestCase):
    def test_tape_future(self):
        a=quotes(100)
        q=np.tile([1e6,500.,600000.],(100,1))
        x,h,ok=vectors(a,q,np.array([40]))
        q[41:]=0
        a[41:]=np.nan
        x2,h2,ok2=vectors(a,q,np.array([40]))
        self.assertTrue(ok[0] and ok2[0])
        np.testing.assert_array_equal(x,x2)
        np.testing.assert_array_equal(h,h2)
        np.testing.assert_allclose(x[0,:4],.2)
        q[30]=np.nan
        _,_,valid=vectors(a,q,np.array([40]))
        self.assertFalse(valid[0])

    def test_cost_aware_hold(self):
        np.testing.assert_allclose(continuation(np.array([.005,-.003]),np.array([1,-1,0]),np.array([1.,2.,1.2])),
                                   [0.,0.,.0084])
        j=next_state(np.array([0,12,12,24]),np.array(["X","X","Y","Y"]))
        np.testing.assert_array_equal(j,[1,-1,3,-1])

    def test_policy_stop_and_counterfactual(self):
        t=96
        q=pd.DataFrame(dict(sym=["TEST"]*4,t=t+np.arange(4)*12))
        for k in (1,2,3):
            q[f"q_1_{k}"]=[.01,-.003,.015,.005]
            q[f"q_-1_{k}"]=[-.01,.003,-.004,.01]
        orders=pd.DataFrame([dict(sym="TEST",t=t,side=1,qty=1.,px=100.)])
        f,b=schedule(orders,q)
        self.assertEqual((f[0],b[0]),(12,24))
        # Changing everything after the first exit cannot improve that exit.
        z=q.copy()
        z.loc[z.t>108,"q_1_1"]=1.
        self.assertEqual(schedule(orders,z)[0][0],12)
        self.assertEqual(schedule(orders,q[q.t!=108])[0][0],12)
        a=quotes(400)
        a[110,5]=101
        a[122,5]=96
        with patch.object(ledger,"bars",return_value=a):
            trade,curve,miss=execute(orders,q,"Q","init")
        self.assertEqual(len(miss),0)
        self.assertEqual(trade.leave.iloc[0],110)
        self.assertEqual(trade.reverse_exit.iloc[0],122)
        self.assertAlmostEqual(trade.opposite.iloc[0],4.-.196)
        self.assertAlmostEqual(curve.pnl.sum(),.799)

    def test_training_stats(self):
        a=np.array([[1.,np.nan],[2.,0.],[3.,3.]])
        f=standard(a)
        self.assertEqual(transform(a,f)[0,1],0)
        self.assertEqual(transform(np.array([[1e8,1e8]]),f).max(),8.)
        self.assertEqual(calibration(np.zeros(5)),.003)
        self.assertEqual(calibration(np.array([-1.,-.1]),rl=True),0.)

    def test_threshold_not_future_rank(self):
        f=pd.DataFrame(dict(sym=["X","Y"],t=[90,94],px=100.,depth=1e5,amount=2e5,vol288=.1,
                            R=[-.01,1.],R_cut=.005))
        p=signals(f,"R").iloc[0]
        self.assertEqual(p.side,-1)
        f.loc[1,"R"]=-100
        pd.testing.assert_series_equal(p,signals(f,"R").iloc[0])
        f["R"]=np.nan
        self.assertTrue(signals(f,"R").empty)

    def test_ablations(self):
        self.assertTrue(set(COLUMNS["P"])<set(COLUMNS["T"])<set(COLUMNS["I"])<set(FULL))
        self.assertEqual(COLUMNS["D0"],FULL)
        assert all(COLUMNS[k]==FULL for k in ("X","R","Q","N"))
        x=pd.DataFrame({"use_book":[0.,1.,np.nan]})
        np.testing.assert_array_equal(thin(x,"D0"),thin(x,"D1"))
        self.assertEqual(thin(x,"D1").sum(),1)


class ArchiveChecks(unittest.TestCase):
    def test_cohort(self):
        f=pd.read_parquet(ROOT/"cohort.parquet")
        assert (f.sym.eq(CASE)==f.tag.eq("case")).all()
        self.assertFalse(f.duplicated(["sym","t"]).any())
        for tag in TAGS:
            x=pd.read_parquet(STORE/f"{tag}_base.parquet")
            assert x.t.between(WINS[tag][0],WINS[tag][1]-1).all()
            assert x.span24.ge(.30).all() and x.run.ge(.25).all()
            assert x.span4.ge(.08).all() and x.hour_amt.ge(3e6).all()
            self.assertEqual(len(x),int(f.tag.eq(tag).sum()))
            if tag not in SOURCES:
                self.assertFalse((STORE/f"{tag}_labels.parquet").exists())

    def test_labels(self):
        for tag in SOURCES:
            s=pd.read_parquet(STORE/f"{tag}_base.parquet",columns=["t","sym"])
            y=pd.read_parquet(STORE/f"{tag}_labels.parquet")
            self.assertTrue(y.loc[s.t+HOLD+2>=WINS[tag][1],"y4"].isna().all())
            for n in np.flatnonzero(y.y4.notna())[::9001]:
                r=s.iloc[n]
                a=history.bars(tag,r.sym)
                i=r.t+2-history.start(tag)
                for name,h in [("y1",12),("y4",48)]:
                    k=a[i+1:i+1+h]
                    cash=np.nansum(k[:,7].astype(float)*k[:,8].astype(float))
                    want=(float(a[i+h,5])-a[i,5]-cash)/a[i,5]
                    self.assertAlmostEqual(y.loc[n,name],want,places=6)

    def test_depth_sample(self):
        z=pd.read_parquet(ROOT/"depth/aligned.parquet")
        assert z.loc[z.depth_ok,"depth_age_s"].between(60,120).all()
        selection=pd.read_csv(ROOT/"depth/selection.csv")
        import hashlib
        for r in selection.itertuples():
            want=(int(hashlib.sha256((r.sym+r.day).encode()).hexdigest(),16)%5==0 or r.sym==CASE)
            self.assertEqual(bool(r.selected),want)


if __name__=="__main__":
    unittest.main()
