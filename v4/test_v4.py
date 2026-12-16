"""Research and release invariants. Run the full suite after both windows and case replay."""
import unittest
from unittest.mock import patch
from base import *
import stages,learn,book,experiment as exp,targets
from controls import worst

class Unit(unittest.TestCase):
    def test_trailing_extremes(self):
        a=np.array([1.,np.nan,-1.,4.,2.,8.,0.,-2.,-1.])
        for n in (1,2,3,4,6):
            ref=pd.Series(a).rolling(n,min_periods=1).max().to_numpy(copy=True)
            ref[:n-1]=np.nan
            np.testing.assert_array_equal(stages.high(a,n),ref)
            np.testing.assert_array_equal(stages.low(-a,n),-ref)

    def test_refractory(self):
        np.testing.assert_array_equal(stages.spaced(np.array([7,8,9,46,54,55,100,110])),[7,55,110])

    def test_trail_and_stop(self):
        closes=np.full((2,288),100.)
        closes[0,14:16]=130
        closes[0,16]=113
        closes[1,2]=81
        price=np.array([100.,100.])
        side=np.array([1,1])
        np.testing.assert_array_equal(book.barrier(closes,price,side,2),[288,4])
        np.testing.assert_array_equal(book.barrier(closes,price,side,2,True),[18,4])
        np.testing.assert_array_equal(book.barrier(closes,price,-side,3),[17,288])

    def test_minute_holes(self):
        t=pd.DataFrame(dict(sym=["A"]*3,enter=[-3,-2,-4],leave=[-2,0,-3],pnl=[4.,4.,4.],nominal=[100.]*3))
        r=worst(t,{"A":np.array([-2])})
        self.assertEqual(r["suspected"],1)
        self.assertAlmostEqual(r["gap_floor"],-92/100000.)

    def test_holdout_clock(self):
        for k,(src,a,b,tag) in learn.FOLDS.items():
            assert START[src]<=tick(a)<tick(b)<=END[src]
            assert WINS[tag][0]<=tick(a)<tick(b)<=WINS[tag][1]
        self.assertEqual(WINS["external"][1],START["recent"])
        self.assertTrue(WINS["external"][0]<0)

    def test_relative_week(self):
        z=pd.DataFrame(dict(pnl=[1.,3.,-1.],opposite=[-3.,-1.,.5],sym=["AA","BB","AA"],
                 enter=[-8*DAY+1,-2*DAY+1,-DAY+1]))
        c=pd.DataFrame(dict(pnl=np.ones(8*DAY),btc_net=np.ones(8*DAY)))
        with patch.object(inference,"sign_p",return_value=.42) as sim:
            d=exp.inference_row(z,c,-8*DAY)
        np.testing.assert_allclose(sim.call_args_list[1].args[0],[4/100000,-.75/100000])
        self.assertEqual(d["raw"],.42)

    def test_empty_entry(self):
        x=pd.DataFrame({k:[] for k in stages.META+["fold","A"]})
        orders,checks=book.plan(x,"A","valid")
        self.assertEqual(checks["signals"],0)
        self.assertEqual(len(orders),0)

    def test_shift_fitted_action(self):
        a=np.full((601,11),np.nan,dtype=float)
        a[:,:6]=[100.,101.,99.,100.,200000.,100.]
        a[:,9:]=[120000.,120.]
        a[::12,7:9]=[.0001,101.]
        i=np.array([150])
        for d in targets.DECISIONS:
            j=i+d-2
            pre=targets.state(a,i,j,1)
            alt=a.copy()
            alt[int(j[0])+1:]=np.nan
            np.testing.assert_array_equal(pre,targets.state(alt,i,j,1))
            self.assertAlmostEqual(pre[0,11],-np.sum(np.isfinite(a[i[0]+1:j[0]+1,RATE]))*.000101,places=6)

    def test_stage_prefix(self):
        z=targets.load_events("recent")
        for i,r in enumerate(z.iloc[::4700].itertuples()):
            a=bars("recent",r.sym)
            btc=bars("recent","BTCUSDT")
            n=r.t+1
            local=max(0,n-3*DAY)
            g=stages.detect(a[local:n],btc[local:n])
            # Detection uses a refractory clock, so reconstruct on the full prefix if a previous trigger matters.
            if not any(n-1-local in v[0] for v in g):
                local=0
                g=stages.detect(a[:n],btc[:n])
            sel=[]
            for idx,name,prev,fees,run in g:
                keep=idx==n-1-local
                if keep.any():
                    sel.append((idx[keep],name,prev[keep],fees[keep],run[keep]))
            self.assertEqual(len(sel),1)
            t=stages.feature_rows(a[local:n],btc[local:n],sel,local,r.sym)
            pd.testing.assert_frame_equal(t,z.iloc[[r.Index]].reset_index(drop=True),check_exact=False,atol=1e-7,rtol=1e-6)

class Results(unittest.TestCase):
    def test_models(self):
        for fold,(source,begin,end,tag) in learn.FOLDS.items():
            m=json.loads((MODELS/fold/"design.json").read_text())
            assert m["first"]==tick(begin) and m["last"]==tick(end)
            assert m["last_label"]<=m["split"]-DAY and m["split"]==tick(begin)-60*DAY
            assert m["n"]>1000 and m["cal"]>0
            assert not set(m["cols"])&{"sym","t","px","stage",*targets.YCOLS}
            x=pd.read_parquet(STORE/(fold+"_scores.parquet"))
            assert x.t.between(tick(begin),tick(end)-1).all() and CASE not in set(x.sym)
            assert (x.q05<=x.q50).all() and (x.q50<=x.q95).all()
            assert (x.u10>=x.u20).all() and (x.u20>=x.u50).all()
            assert not x.duplicated(["sym","t"]).any()
            assert x.G.eq(x.K).all() and x.K.eq(x.L).all()

    def test_raw_signals(self):
        for src in START:
            z=targets.load_events(src)
            for k in ("r3","r6","r12","clv48","span288","vol288","last_rate"):
                assert np.isfinite(z[k]).all()
            assert z.groupby(["sym","stage"]).t.diff().dropna().ge(48).all()
            assert z.span288.ge(.10-1e-6).all()
            for row in z.iloc[::1237].itertuples():
                a=bars(src,row.sym)
                end=row.t-START[src]
                self.assertAlmostEqual(row.px,float(a[end,C]))
                self.assertAlmostEqual(row.last_rate,float(a[end-int(row.fee_age),RATE]))
                if np.isfinite(row.buy6):
                    amt=a[end-5:end+1]
                    self.assertAlmostEqual(row.buy6,2*amt[:,B].astype(float).sum()/amt[:,Q].astype(float).sum()-1,places=6)

    def test_orders(self):
        for tag in ("test","external","case","valid","early","qlib"):
            root=OUT/tag
            base=pd.read_parquet(root/"G_orders.parquet")
            for k in learn.NAMES:
                o=pd.read_parquet(root/f"{k}_orders.parquet")
                if k in "KL":
                    pd.testing.assert_frame_equal(o,base,check_exact=True)
                if len(o):
                    assert o.sym.eq(CASE).eq(tag=="case").all()
                    assert o.t.min()>=WINS[tag][0] and o.t.max()+DAY+3<WINS[tag][1]
                    assert o.groupby("sym").t.diff().dropna().ge(DAY+3).all()
                z=pd.read_parquet(root/f"{k}_trades.parquet")
                self.assertEqual(len(z)+int(o.missed.sum()),len(o))
                if len(z):
                    assert z.enter.eq(z.t+2).all() and (z.leave<=z.enter+DAY).all()
                    assert (z.reverse_exit<=z.enter+DAY).all()
                    assert (z.groupby("sym").leave.shift().fillna(WINS[tag][0]-1)<z.enter).all()
                    np.testing.assert_allclose(z.pnl,z.price+z.funding-z.fees-z.penalty,atol=1.e-7)

    def test_equity(self):
        for tag in ("valid","test","external","case"):
            tab=pd.read_csv(OUT/(("validation" if tag=="valid" else tag)+".csv"))
            assert list(tab.key)==list(learn.NAMES)
            for r in tab.itertuples():
                root=OUT/tag
                z=pd.read_parquet(root/f"{r.key}_trades.parquet")
                c=pd.read_parquet(root/f"{r.key}_5m.parquet")
                pressure=pd.read_parquet(root/f"{r.key}_stress.parquet")
                assert len(c)==WINS[tag][1]-WINS[tag][0]
                assert c.open_orders.max()<=10
                np.testing.assert_allclose(c.equity,ledger.CASH+c.pnl.cumsum())
                self.assertAlmostEqual(c.pnl.sum()/ledger.CASH,r.ret)
                self.assertAlmostEqual(c.stress.sum()/ledger.CASH,r.stress)
                self.assertAlmostEqual(c.drawdown.min(),r.dd)
                if len(z):
                    self.assertAlmostEqual(z.pnl.sum(),c.pnl.sum(),places=5)
                if len(pressure):
                    assert pressure.enter.eq(pressure.t+3).all()
                    self.assertAlmostEqual(pressure.pnl.sum(),c.stress.sum(),places=5)

    def test_tests(self):
        for tag in ("test","external"):
            d=pd.read_csv(OUT/(tag+".csv"))
            assert len(d)==12
            np.testing.assert_allclose(d.raw,d[list(inference.PRIMARY)].max(axis=1))
            pvals=d.raw.to_list()
            reference=[min(1.,max(y*sum(v>=y for v in pvals) for y in pvals if y<=x)) for x in pvals]
            np.testing.assert_allclose(d.holm,reference)
            for name in inference.PRIMARY:
                assert d[name].between(.00001,1.).all()
        gates=pd.read_csv(OUT/"final.csv")
        ok=json.loads((OUT/"accepted.json").read_text())
        assert gates[gates.passed].key.tolist()==ok
        assert all(gates.loc[gates.passed,c].isna().all() for c in ["failed_main","failed_external"])
        assert not gates.loc[gates.passed,"duplicate"].any()
        for row in gates.itertuples():
            if row.passed:
                assert row.valid and max(row.main_holm,row.external_holm)<=.05

if __name__=="__main__":
    unittest.main()
