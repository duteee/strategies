"""Supplementary verification without reading any new market data."""
import tempfile,unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
from base import *
import forecast, tail_check,race


class MoreChecks(unittest.TestCase):
    def test_concordance(self):
        tail_check.check_implementation()

    def test_barrier_sequence(self):
        day=DAY
        feed=pd.DataFrame(dict(t=[0],sym=["DEMOUSDT"]))
        def result():
            with patch.object(race,"bars",return_value=path):
                return race.outcomes(feed,"recent",day+3)[0]
        path=np.ones((day+3,11))
        np.testing.assert_array_equal(result(),[0,0,0])
        path[2,C]=1.21
        path[-1,VW]=1.3
        np.testing.assert_array_equal(result(),[1,1,0])
        path[3,C]=.8
        np.testing.assert_array_equal(result(),[1,0,1])
        path[2:4,C]=[.8,1.25]
        np.testing.assert_array_equal(result(),[2,0,1])
        path[5,VW]=np.nan
        assert np.isnan(result()).all()

    def test_observation_journal(self):
        # Synthetic timestamps in a temporary sandbox outside the real observation ledger.
        x=forecast.load_events("recent").iloc[:4].copy().reset_index(drop=True)
        d=forecast.contract()
        with tempfile.TemporaryDirectory(dir=ROOT,prefix="check_obs_") as temp:
            folder=Path(temp).resolve()
            assert folder.parent==ROOT.resolve() and folder.name.startswith("check_obs_")
            with patch.object(forecast,"ROOT",folder),patch.object(forecast,"contract",return_value=d),redirect_stdout(StringIO()):
                (folder/"method.sha256").write_bytes((ROOT/"method.sha256").read_bytes())
                (folder/"recent_models.sha256").write_bytes((ROOT/"recent_models.sha256").read_bytes())
                p=folder/"synthetic.parquet"
                with self.assertRaises(ValueError):
                    forecast.record("2026-12-13",p)
                for j,utc in enumerate(("2027-01-01","2027-01-02")):
                    z=x.iloc[:(4 if j==0 else 0)].copy()
                    z["t"]=tick(utc)+np.arange(len(z))
                    z.to_parquet(p,index=False)
                    forecast.record(utc,p)
                    dest=folder/"forward"/utc
                    rec=json.loads((dest/"record.json").read_text())
                    self.assertEqual(rec["events"],len(z))
                    self.assertEqual(rec["eligibility"],False)
                    self.assertEqual(rec["scores_sha256"],digest(dest/"all_scores.parquet"))
                    if j:
                        self.assertEqual(rec["previous"],digest(folder/"forward"/"2027-01-01"/"record.json"))
                    with self.assertRaises(FileExistsError):
                        forecast.record(utc,p)

if __name__=="__main__":
    unittest.main()
