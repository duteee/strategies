"""Synthetic guardrails plus independent checks on frozen predictions."""
import unittest
from unittest.mock import patch
from train6 import *
from shared6 import *

class Rules(unittest.TestCase):
    def frame(self):
        n=480
        rnd=np.random.default_rng(6)
        return pd.DataFrame(dict(sym=["AAAUSDT"]*n,t=np.arange(n),stage=np.arange(n)%6,Direct=rnd.random(n),
               v=rnd.random(n),d=rnd.random(n),nv=rnd.random(n),nd=rnd.random(n),risk=rnd.random(n),
               long=rnd.normal(0,.02,n),short=rnd.normal(0,.02,n)))
    def test_no_future_cutoff(self):
        f=self.frame()
        h=f.copy()
        h.loc[410:,["short","long","v","d","nv","nd","risk"]]=1.
        self.assertEqual(apply(f,320),apply(h,320))
        pd.testing.assert_frame_equal(f.iloc[:410],h.iloc[:410])
    def test_case_exclusion(self):
        f=self.frame()
        f.loc[30,"sym"]=CASE
        with self.assertRaises(AssertionError):
            apply(f,320)
    def test_path_disjoint(self):
        f=self.frame()
        apply(f,320)
        self.assertFalse((f.PathLong.gt(0)&f.PathShort.lt(0)).any())
        np.testing.assert_array_equal(f.PathBoth,f.PathLong+f.PathShort)
        self.assertFalse(f.PathLong[f.stage==5].any())
    def test_ties_abstain(self):
        f=self.frame()
        f.loc[402,["short","long"]]=.5
        f.loc[405,["short","long"]]=-.1
        apply(f,320)
        self.assertEqual(f.loc[402,"PathBoth"],0.)
        self.assertEqual(f.loc[405,"PathBoth"],0.)
    def test_tail_signs(self):
        f=self.frame()
        f.loc[400:401,"v"]=1.
        f.loc[400,"d"]=0.
        f.loc[401,["stage","d"]]=[2,1.]
        apply(f,320)
        self.assertLess(f.at[400,"Switch"],0.)
        self.assertGreater(f.at[401,"Switch"],0.)
        self.assertLess(f.at[400,"Down"],0.)
        self.assertEqual(f.at[401,"Down"],0.)
    def test_filters(self):
        f=self.frame()
        pars=apply(f,320)
        self.assertTrue(f[f.Guard.lt(0)].risk.le(pars["Guard"]["risk_max"]).all())
        self.assertTrue(f[f.Fade.lt(0)].stage.isin([1,2]).all())
        self.assertTrue(f[f.Break.lt(0)].stage.eq(5).all())

class Trades(unittest.TestCase):
    def market(self):
        a=np.zeros((420,11),dtype=float)
        a[:,[VW,C,MARK]]=100.
        a[:,Q]=1e6
        a[:,RATE]=np.nan
        a[[96,192,288,384],RATE]=0.
        return a
    def test_opposite_stop_is_independent(self):
        price=np.array([100.,100.])
        closes=np.full((2,288),100.)
        closes[:,4]=116.
        closes[:,56]=84.
        np.testing.assert_array_equal(book.barrier(closes,price,np.array([1,-1]),2),[58,6])
        np.testing.assert_array_equal(book.barrier(closes,price,np.array([1,-1]),3),[59,7])
    def test_carry_direction_and_exit(self):
        a=self.market()
        a[96,RATE]=.1 # entry excluded
        a[192,RATE]=.01
        a[288,RATE]=-.005
        a[384,RATE]=.003 # exit included
        y=directed(a,np.array([94]))[0]
        np.testing.assert_allclose(y,[-.010,.006,-.015,-.007,0],atol=1e-12)
        with patch.object(b.ledger,"BAND",np.inf):
            for j,side in enumerate((1,-1)):
                z,delta,_=b.ledger.trade(a,a,96,288,1.,side,False)
                self.assertAlmostEqual(z["pnl"]/100,y[j])
                self.assertAlmostEqual(z["no_credit"]/100,y[j+2])
                self.assertAlmostEqual(z["pnl"],delta.sum())
    def test_short_gap_not_clipped(self):
        a=self.market()
        a[102,C]=116.
        a[104,VW]=225.
        y=directed(a,np.array([94]))[0]
        self.assertAlmostEqual(y[1],-1.25325)
        self.assertEqual(y[4],1)
        with patch.object(b.ledger,"BAND",np.inf):
            z,delta,_=b.ledger.trade(a,a,96,8,1.,-1,False)
            self.assertAlmostEqual(z["pnl"]/100,y[1])
            self.assertLess(z["pnl"],-z["nominal"])
    def test_slot_sharing(self):
        names=["AAAUSDT","AAAUSDT"]+[f"TEST{k}USDT" for k in range(10)]
        x=pd.DataFrame(dict(t=[30,31]+[32]*10,sym=names,vol288=.1,depth=50000.,px=.1,amount=2e5,
            priority=1.,side=[1,-1]+[-1,1]*5))
        z,skip=b.ledger.plan(x,(0,1000),288)
        self.assertEqual((len(z),skip["reserved"],skip["slots"]),(10,1,1))
        self.assertEqual(z.sym.nunique(),10)
    def test_opposite_minute_slippage(self):
        a=self.market()
        a[96,b.LATE]=98.
        a[106,b.LATE]=104.
        z=b.ledger.trade(a,a,96,10,1.,-1,False)[0]
        self.assertAlmostEqual(z["late_loss"],6.)
        self.assertAlmostEqual(b.ledger.trade(a,a,96,10,1.,1,False)[0]["late_loss"],0.)

class Frozen(unittest.TestCase):
    def test_fold_timing_and_scores(self):
        for fold in FOLDS:
            folder=MODEL/fold
            cfg=json.loads((folder/"design.json").read_text())
            self.assertLessEqual(cfg["latest"]+DAY,cfg["split"])
            self.assertEqual(cfg["split"]+DAY*60,cfg["first"])
            self.assertEqual(len(cfg["columns"]),81)
            self.assertFalse(set(cfg["columns"])&{"t","sym","px","netlong","netshort","long","short","risk"})
            c,p=(pd.read_parquet(folder/(k+".parquet")) for k in ("calibration","scores"))
            self.assertFalse(c.sym.eq(CASE).any())
            self.assertTrue(c.t.between(cfg["split"],cfg["first"]-1).all())
            f=pd.concat([c,p],ignore_index=True)
            ref=f[list(LABELS)].copy()
            pars=apply(f,cfg["first"])
            self.assertEqual(pars,cfg["cuts"])
            pd.testing.assert_frame_equal(f[list(LABELS)],ref,check_exact=True)
    def test_universe(self):
        for tag in TAGS:
            z=scores(tag)
            self.assertFalse(z.sym.eq(CASE).any() or z.duplicated(SYMT).any())
            self.assertTrue((z.PathLong+z.PathShort==z.PathBoth).all())
            self.assertFalse(z.loc[z.stage.eq(5),["Mirror","Switch","Down","Neural","PathLong"]].any().any())
            self.assertTrue(z[["Mirror","Down","Fade","Break","PathShort","Guard"]].le(0).all().all())
        self.assertTrue(scores("case").sym.eq(CASE).all())

if __name__=="__main__":
    unittest.main(verbosity=2)
