"""Independent numerical, selection and time checks on the generated artifacts."""
import unittest
from common import *
from panels import NAMES, COLUMNS, FULL, FOLDS, read, train_frame
from learners import fit_mask,fit_rows
from run_experiment import DESIGN,DEVELOP,EVALUATION
from engine import schedule

DIAG=OUT/"diagnostics"
CONT=DIAG/"continuation"


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.final=pd.read_csv(OUT/"final.csv").set_index("key")
        cls.valid=pd.read_csv(OUT/"validation.csv").set_index("key")

    def test_locks(self):
        for lock in (DESIGN,DEVELOP,EVALUATION,CONT/"predictions.sha256"):
            verify(lock)
        self.assertEqual(len([p for p in (DEVELOP.read_text()+EVALUATION.read_text()).splitlines()
                              if "../v2/data/" in p and p.endswith(".npy")]),1975)
        rep=json.loads((ROOT/"replication.json").read_text())
        assert rep["evaluation_hash"]==digest(EVALUATION)
        assert all(rep[k]["bytes"]==rep[k]["exact"]>0 for k in ("weights","development_predictions","evaluation"))

    def test_training_exclusions(self):
        for k in COLUMNS:
            assert not set(COLUMNS[k]).intersection({"x_coverage","sym","t","y1","y4","ratio1","ratio4","idx"})
        full=train_frame()
        for fold,(start,_) in FOLDS.items():
            z,skipped=fit_rows(full,fold)
            assert (z.t+HOLD+3<=start-DAY).all()
            meta={}
            for kind in ("main","deep"):
                meta.update(json.loads((MODELS/fold/(kind+".json")).read_text()))
            for k in COLUMNS:
                m=fit_mask(z,k)
                self.assertEqual(int(m.sum()),meta[k]["n"])
                self.assertEqual(skipped,meta[k]["skipped"])
                if k in ("N","Q","R","X","D0","D1"):
                    assert z.loc[m,"x_coverage"].eq(1).all()
            np.testing.assert_array_equal(fit_mask(z,"D0"),fit_mask(z,"D1"))
            assert (MODELS/fold/"N.pt").is_file()
        for r in pd.read_csv(CONT/"training.csv").itertuples():
            assert r.through+DAY<=FOLDS[r.fold][0]

    def test_all_scenarios(self):
        for tag in ("valid","test","case"):
            ref=pd.read_csv(OUT/({"valid":"validation","test":"final","case":"case"}[tag]+".csv")).set_index("key")
            for k in NAMES:
                for stress in (False,True):
                    suffix="stress" if stress else "trades"
                    z=pd.read_parquet(OUT/tag/f"{k}_{suffix}.parquet")
                    r=ref.loc[k]
                    if not len(z):
                        assert tag=="case" and not r.n
                        continue
                    assert z.sym.eq(CASE).eq(tag=="case").all()
                    assert (z.enter==z.t+2+int(stress)).all()
                    assert (z.leave>z.enter).all() and (z.leave<=z.enter+HOLD).all()
                    assert (z.groupby("sym",observed=True).leave.shift().fillna(-1)<z.enter).all()
                    np.testing.assert_allclose(z.price+z.funding-z.fees-z.penalty,z.pnl,atol=1e-7)
                    np.testing.assert_allclose(z.pnl.sum()/ledger.CASH,r.stress if stress else r.ret,atol=1e-11)
                    if tag!="case":
                        c=pd.read_parquet(OUT/tag/f"{k}_5m.parquet")
                        assert c.open_orders.max()<=10 and c.open_orders.min()>=0
                        np.testing.assert_allclose(c["stress" if stress else "pnl"].sum(),z.pnl.sum(),atol=1e-7)
                        np.testing.assert_allclose(c.equity,ledger.CASH+c.pnl.cumsum())
                        np.testing.assert_allclose(c.drawdown.min(),r.dd,atol=1e-12)

    def test_gates(self):
        d=self.final
        assert len(d)==13 and (d.index==list(NAMES)).all()
        ok=(self.valid[["q3","q4","ret","stress"]].min(axis=1)>0)&(self.valid.n>=40)&(self.valid.coins>=15)
        np.testing.assert_array_equal(d.pass_valid,ok)
        np.testing.assert_allclose(d.raw,d[list(inference.PRIMARY)].max(axis=1))
        for col in inference.PRIMARY:
            assert d[col].between(1/(inference.N+1),1.).all()
        # Independent rank-wise implementation of Holm step down.
        vals=d.raw.sort_values()
        np.testing.assert_allclose(d.loc[vals.index,"holm"],(vals*np.arange(len(vals),0,-1)).cummax().clip(upper=1))
        for r in d.reset_index().itertuples():
            assert all(reason in r.failed for reason in inference.gate(r))
        self.assertEqual(json.loads((OUT/"accepted.json").read_text()),d.index[d.passed].tolist())
        np.testing.assert_allclose(d.sharpe_daily,pd.read_csv(ROOT/"qlib_risk.csv").information_ratio)
        ci=pd.read_csv(OUT/"incremental.csv")
        for r in ci.itertuples():
            self.assertAlmostEqual(r.delta,d.loc[r.treatment,"ret"]-d.loc[r.reference,"ret"])
        self.assertEqual(len(ci),7)

    def test_q_schedule(self):
        orders=pd.read_parquet(OUT/"test/Q_orders.parquet")
        scores=pd.read_parquet(OUT/"test_scores.parquet")
        z=pd.read_parquet(OUT/"test/Q_trades.parquet")
        a,b=schedule(orders,scores)
        idx=pd.MultiIndex.from_frame(orders[["sym","t"]]).get_indexer(pd.MultiIndex.from_frame(z[["sym","t"]]))
        assert idx.min()>=0
        np.testing.assert_array_equal(a[idx],z.policy_h)
        assert (z.reverse_exit<=z.enter+b[idx]).all()
        assert np.isfinite(z.opposite).all()
        np.testing.assert_array_equal(scores.D0.notna(),scores.D1.notna())

    def test_calibration_and_minute(self):
        s=pd.read_csv(DIAG/"seeds/all.csv")
        self.assertEqual(set(s.seed),set(range(SEED,SEED+5)))
        for k in ("ret","stress","n"):
            self.assertAlmostEqual(s.iloc[0][k],self.final.loc["N",k])
        for path in (OUT,CONT,DIAG/"pairs"):
            m=pd.read_csv(path/"minute_supplement.csv")
            for row in m.itertuples():
                z=pd.read_parquet(path/"qlib"/(row.key+"_trades.parquet"))
                assert len(z)==row.total and row.earlier_missing==z.late_loss.isna().sum()
                assert row.remaining<=row.earlier_missing and row.updated<=z.pnl.sum()/ledger.CASH+1e-10

    def test_exploratory(self):
        for name in ("continuation","pairs"):
            d=pd.read_csv(DIAG/name/"exploratory.csv")
            assert not d.eligible.any()
            for r in d[d.tag=="test"].itertuples():
                folder=DIAG/name/"test"
                z=pd.read_parquet(folder/f"{r.key}_trades.parquet")
                assert not z.sym.eq(CASE).any()
                self.assertAlmostEqual(r.ret,z.pnl.sum()/ledger.CASH)
                if name=="pairs":
                    o=pd.read_parquet(folder/f"{r.key}_orders.parquet")
                    assert (o.groupby("t").side.sum()==0).all()
                    assert (o.groupby("t").ticket.nunique()==1).all()
                    assert o.groupby("t").size().eq(2).all()
                else:
                    assert z.side.eq(1).all() and (z.leave-z.enter==DAY).all()
        for tag in ("valid","test","case"):
            z=pd.read_csv(CONT/tag/"outcomes.csv")
            assert z.sym.eq(CASE).eq(tag=="case").all()
            assert z.groupby("sym").t.diff().dropna().ge(DAY).all()
            for i in z[z.outcome.notna()].iloc[::79].itertuples():
                s=history.panel(tag)
                x=history.bars(s,i.sym)
                j=i.t+2-history.start(s)
                self.assertAlmostEqual(i.outcome,float(x[j+DAY,5])/float(x[j,5])-1,places=7)

    def test_tcn_causality(self):
        import deep,torch
        deep.determinism()
        net=deep.TCN(len(FULL)).eval()
        h=torch.randn(3,8,24)
        prior=net.tape(h)[:,:,:13].detach()
        h[:,:,13:]=100
        self.assertTrue(torch.equal(prior,net.tape(h)[:,:,:13].detach()))


if __name__=="__main__":
    unittest.main()
