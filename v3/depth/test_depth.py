"""Offline causal checks plus direct, independent reconciliation to archived raw rows."""
import unittest
import numpy as np
import pandas as pd

import align
import checksum
import download as src


class Causality(unittest.TestCase):
    def test_no_standard_levels_remains_unknown(self):
        frame=pd.DataFrame([["2025-01-04 00:03:00",.2,10,100]],
                           columns=["timestamp","percentage","depth","notional"])
        bars,quality=align.quotes(frame,"2025-01-04")
        self.assertEqual(quality["valid_ticks"],0)
        self.assertTrue(np.isnan(bars).all())

    def test_clock_boundaries(self):
        # 121 seconds is stale, 60 is allowed, and 59 is still embargoed.
        seconds=np.array([179, 480, 840, 1141, 1439])
        values=np.ones((len(seconds),4))
        out=align.align_ticks(np.array([300,600,900,1200,1500]),seconds,values)
        np.testing.assert_allclose(out[:,0],[np.nan,480,840,np.nan,1439],equal_nan=True)

    def test_dropping_future_rows_changes_no_signal(self):
        sec=np.arange(1,3001,30)
        quotes=np.stack([sec,sec*2,sec*3,sec*4],axis=1)
        expected=align.align_ticks(np.arange(300,3001,300),sec,quotes)
        for i,t in enumerate(range(300,3001,300)):
            past=sec<=t-60
            real=align.align_ticks(np.array([t]),sec[past],quotes[past])
            np.testing.assert_array_equal(real[0],expected[i])

    def test_incomplete_crossed_or_duplicate_ticks_have_no_invented_depth(self):
        rows=[]
        d="2025-01-04"
        for second in (180,195,210,225,240):
            for p in (-1,1,-5,5,-.2,.2):
                stamp=str(pd.Timestamp(d)+pd.Timedelta(seconds=second))
                if second==195 and p==5:
                    continue
                size=10*abs(p)
                notional=size*(100+p)
                if second==210 and p==-1:
                    notional=size*102
                if second==225 and p==5:
                    notional=size*5
                rows.append((stamp,p,size,notional))
                if second==240 and p==1:
                    rows.append((stamp,p,size,notional))
        bars,quality=align.quotes(pd.DataFrame(rows,columns=["timestamp","percentage","depth","notional"]),d)
        self.assertEqual(quality["valid_ticks"],1)
        self.assertEqual(quality["incomplete"],1)
        self.assertEqual(quality["duplicate_ticks"],1)
        self.assertGreaterEqual(quality["crossed"],1)
        np.testing.assert_allclose(bars[0,1:],[990,1010,4750,5250])
        self.assertTrue(np.isnan(bars[1:]).all())


@unittest.skipUnless((src.ROOT/"aligned.parquet").is_file(),"Build the alignment first")
class Artifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=pd.read_parquet(src.ROOT/"aligned.parquet")
        cls.manifest=pd.read_csv(src.ROOT/"manifest.csv")

    def test_sample_and_unique_utc_keys(self):
        selection=src.selection()
        expected=pd.read_parquet(src.SOURCE)
        expected["day"]=expected.date.dt.strftime("%Y-%m-%d")
        expected=expected.merge(selection,on=["tag","day","sym"],validate="m:1")
        keys=["tag","sym","t"]
        self.assertFalse(self.x.duplicated(["sym","t"]).any())
        pd.testing.assert_frame_equal(self.x[keys],expected.sort_values(["t","sym"])[keys].reset_index(drop=True))
        self.assertEqual(self.x.sym.eq(src.CASE).sum(),self.x.tag.eq("case").sum())
        self.assertTrue((self.x.signal_utc==align.EPOCH+pd.to_timedelta((self.x.t+1)*5,unit="min")).all())

    def test_archive_sample_sha(self):
        checksum.verify()

    def test_clock_bounds_and_sign(self):
        x=self.x
        for prefix,offset in [("depth",0),("depth_prev",300)]:
            age=(x.signal_utc-x[prefix+"_utc"]).dt.total_seconds()-offset
            np.testing.assert_allclose(age,x[prefix+"_age_s"],equal_nan=True)
            self.assertTrue(age.dropna().between(60,120).all())
        self.assertTrue(x.loc[~x.depth_ok,list(align.NAMES)].isna().all().all())
        for w in ("1","5"):
            b,a=x["bid"+w],x["ask"+w]
            np.testing.assert_allclose(x["imb"+w],(b-a)/(a+b),equal_nan=True)
            self.assertTrue(x["dimb"+w].notna().eq(x.depth_ok&x.depth_prev_ok).all())
        self.assertFalse(np.isinf(x.select_dtypes("number")).any().any())

    def test_direct_archive_reconciliation(self):
        # This check uses raw timestamps and exact band labels, not the module's indexing.
        z=self.x[self.x.depth_ok & self.x.depth_prev_ok & self.x.t.mod(288).ne(0)]
        for _,p in z.groupby("tag"):
            for r in p.sample(n=min(3,len(p)),random_state=20261215).itertuples():
                day=(r.signal_utc-pd.Timedelta(minutes=5)).strftime("%Y-%m-%d")
                a=pd.read_csv(src.bodyfile(r.sym,day))
                a["time"]=pd.to_datetime(a.timestamp)
                levels=[]
                for lag,recorded in [(60,r.depth_utc),(360,r.depth_prev_utc)]:
                    cutoff=r.signal_utc-pd.Timedelta(seconds=lag)
                    stamp=a.loc[a.time<=cutoff,"time"].max()
                    self.assertEqual(stamp,recorded)
                    quotes=a[a.time==stamp].set_index("percentage")
                    levels.append(quotes.loc[[-1,1,-5,5],"notional"].to_numpy())
                np.testing.assert_allclose(levels[0],[r.bid1,r.ask1,r.bid5,r.ask5])
                positive=(levels[0]>0)&(levels[1]>0)
                ratios=np.divide(levels[0],levels[1],where=positive,out=np.full(4,np.nan))
                np.testing.assert_allclose(np.log(ratios),
                                           [r.dlog_bid1,r.dlog_ask1,r.dlog_bid5,r.dlog_ask5])

    def test_absent_and_cross_midnight(self):
        z=self.x
        dates=(z.signal_utc-pd.Timedelta(minutes=5)).dt.strftime("%Y-%m-%d")
        absent=self.manifest[self.manifest.status=="not_archived"]
        keys=set(zip(absent.sym,absent.day))
        missing=z[[k in keys for k in zip(z.sym,dates)]]
        self.assertEqual(len(missing),absent.events.sum())
        self.assertFalse(missing.depth_ok.any())
        cross=z[z.t.mod(288).eq(0)&z.depth_prev_ok]
        self.assertGreater(len(cross),0)
        self.assertTrue((cross.depth_prev_utc.dt.normalize()<cross.signal_utc.dt.normalize()).all())


if __name__=="__main__":
    unittest.main()
