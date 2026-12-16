"""V5 synthetic time-boundary tests and audit of the frozen fold artifacts."""
import unittest
from context import *
import scan,dataset,temporal,fit_tree as ft,micro,study,book
from analysis_v5 import first
from sklearn.metrics import roc_auc_score

class TimeOrdering(unittest.TestCase):
    def fixture(self,price=101.4):
        t=420
        a=np.full((800,11),np.nan,dtype="<f4")
        a[:,[O,C,VW]]=100.
        a[:,H]=100.2
        a[:,L]=99.9
        a[:,Q]=1e5
        a[:,B]=5e4
        a[:,N]=200
        a[::96,RATE]=0.
        a[::96,MARK]=100.
        btc=a.copy()
        a[t-50,L]=93.
        a[t-2:t+1,Q]=355000
        a[t-2:t+1,B]=.65*a[t-2:t+1,Q]
        a[t,C]=price
        a[t,H]=max(price,100.2)
        return a,btc,t

    def test_prebreak_phases_and_prefix(self):
        for phase,price in [(3,101.4),(4,100.)]:
            a,btc,t=self.fixture(price)
            chosen=scan.scout(a,btc)
            self.assertEqual([(i.tolist(),k) for i,k,*_ in chosen],[([t],phase)])
            short=scan.scout(a[:t+1],btc[:t+1])
            for full,prefix in zip(chosen[0],short[0]):
                np.testing.assert_equal(full,prefix)

    def test_no_flat_or_missing_taker(self):
        a,btc,t=self.fixture()
        a[t-50,L]=99
        self.assertFalse(scan.scout(a,btc))
        a[t-50,L]=93
        a[t-2,B]=np.nan
        self.assertFalse(scan.scout(a,btc))

    def test_future_shock_features(self):
        a,btc,t=self.fixture()
        indices=np.array([t])
        before=dataset.past(a,btc,indices)
        a[t+1:,:]=1e5
        btc[t+1:,:]=1e-4
        after=dataset.past(a,btc,indices)
        for u,v in zip(before,after):
            np.testing.assert_array_equal(u,v)
        self.assertEqual(before[0].shape,(1,24,11))

    def test_delayed_label(self):
        a,btc,t=self.fixture()
        a[t+1,VW]=500.
        a[t+2,VW]=100.
        a[t+3,C]=83.
        a[t+2+DAY,VW]=156.
        btc[t+2+DAY,VW]=110.
        y=dataset.outcomes(a,btc,np.array([t]),np.array([1.5]))[0]
        np.testing.assert_allclose(y[[0,-3,-2,-1]],[.56,1.,.10,.41],atol=1e-10)
        a[t+99,VW]=np.nan
        self.assertTrue(np.isnan(dataset.outcomes(a,btc,np.array([t]),np.array([1.]))).all())

    def test_tradable_without_future(self):
        x=pd.DataFrame([dict(sym="MOCKUSDT",t=WINS["external"][0]+40,px=1.,vol288=.1,
                           depth=1e6,amount=1e5,fold="jan22",stage=3,Probe=.05)])
        orders,_=book.plan(x,"Probe","external")
        self.assertEqual(len(orders),1)
        self.assertTrue(orders.t.iloc[0]<0)
        self.assertEqual(orders.side.iloc[0],1)

    def test_tail_gradient(self):
        torch=temporal.torch
        z=torch.zeros((3,2),requires_grad=True)
        temporal.loss(z,torch.tensor([1.,0.,1.]),torch.tensor([1.,1.,0.]),2/3).backward()
        self.assertEqual(z.grad[1,1].item(),0.)
        self.assertGreater(z.grad[1,0].item(),0)
        self.assertLess(z.grad[0,1].item(),0)
        self.assertGreater(z.grad[2,1].item(),0)

    def test_causal_convolution(self):
        torch=temporal.torch
        m=temporal.Block(4).eval()
        x=torch.zeros((2,temporal.WIDTH,24))
        pre=m(x)[:,:,:12]
        x[:,:,12:]=100
        torch.testing.assert_close(m(x)[:,:,:12],pre,rtol=0,atol=0)

    def test_frozen_threshold(self):
        x=pd.DataFrame(dict(v=np.linspace(0,1,41),d=.8,t=np.arange(41),sym="MOCKUSDT",stage=4))
        th=ft.assign(x,30,["Split"])
        orig=x.Split.values.copy()
        x.loc[x.t>=30,"v"]=0.
        self.assertEqual(th,ft.assign(x,30,["Split"]))
        np.testing.assert_array_equal(x.Split.values[:30],orig[:30])
        self.assertTrue((x.Split.values[30:]==0).all())

    def test_guards(self):
        z=pd.DataFrame(dict(v=[.8,.1],d=[.75,.25],u=[.5,.2],s=[1.,.6],b=[.5,.25]))
        np.testing.assert_allclose(ft.ranking(z,"Split")[1],[.4,-.05])
        np.testing.assert_allclose(ft.ranking(z,"Large")[1],[.3,.005])
        self.assertAlmostEqual(ft.ranking(z,"Survive")[1][0],.09)

    def test_metric_clock(self):
        end=b.old.MS+300000
        x=pd.DataFrame([dict(t=0,m_n=15,m_asof=end,o_ok=True,d_ok=True,o_asof=end-600000,d_asof=end-60000,o_oi15=.10)])
        self.assertTrue(micro.usable_clock(x).all())
        for field in ("m_asof","o_asof","d_asof"):
            bad=x.copy()
            bad[field]+=1
            with self.assertRaises(AssertionError):
                micro.usable_clock(bad)

    def test_entry_boundary(self):
        series=np.array([10,24,27])
        self.assertEqual(first(series,11,24),24)
        self.assertTrue(np.isnan(first(series,11,23)))
        self.assertTrue(np.isnan(first(series,28,32)))

class FoldTests(unittest.TestCase):
    def test_folds(self):
        for fold,(src,l,r,tag) in ft.FOLDS.items():
            cfg=json.loads((FIT/fold/"design.json").read_text())
            self.assertGreaterEqual(cfg["split"]-cfg["last_label"],DAY)
            self.assertEqual(cfg["first"]-cfg["split"],60*DAY)
            self.assertEqual(len(cfg["cols"]),92)
            self.assertFalse({"sym","t","px","stage","ret","stopped","relative"}&set(cfg["cols"]))
            self.assertEqual(cfg["models"]["v"]["positive"],cfg["models"]["d"]["n"])
            p=pd.read_parquet(FIT/fold/"prediction.parquet")
            a=pd.read_parquet(FIT/fold/"calibration.parquet")
            self.assertTrue(a.t.between(cfg["split"],tick(l)-1).all())
            self.assertTrue(p.t.between(tick(l),tick(r)-1).all())
            self.assertFalse(a.sym.eq(CASE).any())
            if fold!="frozen":
                self.assertFalse(p.sym.eq(CASE).any())
            both=pd.concat([a,p],ignore_index=True)
            self.assertEqual(cfg["thresholds"],ft.assign(both,cfg["first"]))
            pd.testing.assert_frame_equal(both.iloc[len(a):][list(ft.LABELS)].reset_index(drop=True),p[list(ft.LABELS)].reset_index(drop=True),check_exact=True)

    def test_event_completeness(self):
        events=pd.read_parquet(HOME/"events.parquet")
        for tag in ("valid","test","external","case"):
            l,r=WINS[tag]
            ref=events[events.t.between(l,r-1)&events.sym.eq(CASE).eq(tag=="case")]
            p=ft.forecast(tag)
            pd.testing.assert_frame_equal(ref.reset_index(drop=True),p[ref.columns],check_exact=True)

    def test_score_labels(self):
        x=pd.read_parquet(OUT/"diagnostics"/"test_labelled.parquet")
        x=x[x.ret.notna()]
        z=x.loc[x.ret.abs().ge(.2)]
        auc=roc_auc_score(z.ret.gt(0),z.d)
        q=pd.read_csv(OUT/"diagnostics"/"performance.csv")
        self.assertAlmostEqual(auc,q.loc[(q.tag=="test")&(q.model=="Split"),"direction_auc"].iloc[0])

    def test_denominators(self):
        events=pd.read_parquet(HOME/"events.parquet")
        pre=pd.read_parquet(HOME/"preliminary.parquet")
        diff=events.merge(pre,on=["sym","t","stage"],how="outer",indicator=True)
        self.assertEqual((diff._merge=="left_only").sum(),41)
        self.assertTrue((diff._merge!="right_only").all())
        self.assertTrue(diff.t[diff._merge=="left_only"].ge(tick("2026-12-01")).all())
        self.assertEqual(submask(events).sum(),30321)

if __name__=="__main__":
    unittest.main()
