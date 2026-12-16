"""Fast, deterministic regression checks. Does not fetch data or modify original outputs."""
import unittest
from unittest.mock import patch
from rules7 import *
import train7,ledger7,proxy7,labels7,observe7,run7

class CostAndTiming(unittest.TestCase):
    def paths(self):
        a=np.zeros((500,11),dtype=float)
        a[:,[C,VW,MARK]]=100.
        a[:,Q]=1.e6
        a[:,RATE]=np.nan
        a[[0,96,192,288,384],RATE]=0.
        return a
    def test_no_favourable_credit_in_classification(self):
        a=self.paths()
        a[192,RATE]=-.005
        y=labels7.outcome(a,np.array([94]),288)
        z=pd.DataFrame(y,columns=[s+"_"+k for s in ("L","S") for k in labels7.Y])
        self.assertGreater(z.L_net[0],0.)
        self.assertLess(z.L_debit[0],0.)
        self.assertEqual(train7.objective(z,"L","hit")[0],0)
        z.loc[0,"S_debit"]=.15
        self.assertEqual(train7.objective(z,"S","tail")[0],1)
    def test_independent_paths(self):
        a=self.paths()
        a[110,C]=116.
        a[112,VW]=253.
        y=labels7.outcome(a,np.array([94]),288)[0]
        self.assertAlmostEqual(y[0],-.002)
        self.assertLess(y[7],-1.50)
        self.assertEqual(y[10],1.)
    def test_wait(self):
        q=pd.DataFrame(dict(t=[30,40,50,62,70],eta=[3.,6.,7.,5.,np.nan],
                           side=[1,-1,-1,-1,1],pred=[.0005,-.001,-.002,.01,np.nan]))
        for shock in (False,True):
            ticks,w=ledger7.entries("FadeClock",q,shock)
            np.testing.assert_array_equal(w,[2,5,0,0,0])
            np.testing.assert_array_equal(ticks,q.t+2+int(shock)+w)
    def test_exit_notice(self):
        a=np.array([20,20,32])
        plan=np.array([99,99,99])
        advice={("a",1):np.array([20,30]),("a",-1):np.array([29])}
        f=ledger7.forced("a",a,a+2,plan,np.array([1,-1,1]),advice,False)
        np.testing.assert_array_equal(f,[34,33,99])
    def test_guard_already_exited(self):
        a=self.paths()
        a[109,C]=80.
        life=ledger7.lives(a,np.array([100,100]),np.array([7,40]),np.ones(2),2)
        np.testing.assert_array_equal(life,[7,11])
    def test_proxy_future_mask(self):
        v=np.linspace(-.002,.001,700)
        t=np.array([300])
        parts=[np.array([k]) for k in [42,48,6,.001]]
        before=proxy7.estimate(v,t,*parts)
        v[300:]=np.nan
        np.testing.assert_array_equal(before,proxy7.estimate(v,t,*parts))
        v[270]=np.nan
        raw,est=proxy7.estimate(v,t,*parts)
        self.assertTrue(np.isnan(raw[0]))
        self.assertEqual(est[0],.001)
    def test_unknown_cadence(self):
        args=[np.array([k]) for k in [1,np.nan,np.nan,.001]]
        self.assertTrue(np.isnan(proxy7.estimate(np.zeros(1000),np.array([120]),*args)).all())
    def test_funding_inclusion(self):
        a=self.paths()
        a[[96,192,288,384],RATE]=[.02,-.005,.003,.001]
        for s in (-1,1):
            with patch.object(b.ledger,"BAND",np.inf):
                r,chg,_=b.ledger.trade(a,a,96,288,1.,s,False)
            self.assertAlmostEqual(r["funding"],s*.1)
            self.assertAlmostEqual(r["pnl"],chg.sum())
    def test_long_reservation(self):
        n=horizon("Drift")
        x=pd.DataFrame(dict(t=[30,30+n+2,30+n+3],sym="TESTUSDT",vol288=.10,depth=1e5,px=10.,amount=1e5))
        z,skip=b.ledger.plan(x,(0,2000),n)
        self.assertEqual(len(z),2)
        self.assertEqual(skip["reserved"],1)
    def test_duplicates(self):
        self.assertTrue(run7.duplicate(["CrossS"],"WaitL",{}))
        self.assertTrue(run7.duplicate(["Fade"],"Both",{}))
        self.assertTrue(run7.duplicate(["Stall"],"Roll",{("Stall","Roll"):.51}))
        self.assertFalse(run7.duplicate(["Stall"],"Roll",{("Stall","Roll"):.5}))

class Outputs(unittest.TestCase):
    def test_folds(self):
        for fold in FOLDS:
            folder=FIT/fold
            cfg=json.loads((folder/"design.json").read_text())
            self.assertEqual(cfg["split"]+60*DAY,cfg["first"])
            self.assertFalse(set(cfg["features"])&{"sym","t","px","price","debit","net","funding"})
            for rec in cfg["training"].values():
                self.assertLessEqual(rec["expiry"]+DAY,cfg["split"])
            z=pd.read_parquet(folder/"calibration.parquet")
            self.assertTrue(z.t.between(cfg["split"],cfg["first"]-1).all())
            self.assertFalse(z.sym.eq(CASE).any())
            self.assertEqual(assign(z,cfg["first"]),cfg["thresholds"])
    def test_cadence(self):
        for tag in TAGS:
            x=scores(tag)
            self.assertFalse(x.sym.eq(CASE).any())
            a=x[x.CrossS.ne(0)]
            self.assertTrue(a.eta.eq(6).all() and a.pred.le(-.0005).all())
            np.testing.assert_array_equal(a.CrossS,-a.CrossL)
            np.testing.assert_array_equal(a.CrossS,a.WaitS)
    def test_account_alignment(self):
        for tag in TAGS:
            for keys in (("CrossS","CrossL","WaitS","WaitL"),("Start","StartClock"),("Hot","HotClock"),("Fade","FadeClock")):
                f=[pd.read_parquet(OUT/tag/(k+"_orders.parquet"),columns=SYMT+["qty"]) for k in keys]
                for g in f[1:]:
                    pd.testing.assert_frame_equal(f[0],g,check_exact=True)
    def test_gate_decomposition(self):
        x=pd.read_csv(DIAG/"timing.csv")
        z=x.pivot(index=["tag","key","shock"],columns="variant",values="delta")
        np.testing.assert_allclose(z.joint,z.defer+z.exit+z.interaction,atol=1.e-11)
        np.testing.assert_allclose(z.joint,z.entry_half+z.exit_half,atol=1.e-11)
    def test_charges_and_pnl(self):
        x=pd.read_csv(DIAG/"changes.csv")
        np.testing.assert_allclose(x.net,x.price+x.funding+x.cost+x.penalty,atol=1.e-11)
    def test_no_forward_until_closed(self):
        future="2099-01-01"
        with patch.object(observe7,"contract",lambda:None):
            with self.assertRaises(ValueError):
                observe7.archive(future,"not_a_real_path")
        self.assertFalse((ROOT/"observations"/future).exists())
if __name__=="__main__":unittest.main(verbosity=2)
