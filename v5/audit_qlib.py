"""Microsoft Qlib provider replay and independent additive-account risk check."""
import qlib
from qlib.data import D
from qlib.data.cache import H as Cache
from qlib.contrib.evaluate import risk_analysis
from context import *
import snapshot

def check_all():
    qlib.init(provider_uri=str(snapshot.SNAPSHOT),kernels=1,dataset_cache=None,expression_cache=None)
    times=pd.DatetimeIndex(D.calendar(freq="1min"))
    assert times.equals(pd.date_range("2026-09-15",periods=90*1440,freq="min"))
    syms=D.list_instruments(D.instruments("all"),freq="1min",as_list=True)
    use=sorted(s for s in syms if s.endswith("USDT") and s not in snapshot.EXCLUDE)
    old=pd.read_csv(b.V3/"snapshot_check.csv")
    assert use==old.sym.to_list()
    results=[]
    for row in old.itertuples():
        z=D.features([row.sym],snapshot.FIELDS,freq="1min").droplevel("instrument")
        assert z.index.is_unique and z.index.isin(times).all()
        a=snapshot.aggregate(z.reindex(times).to_numpy(dtype=np.float32))
        p=b.V2/"local"/(row.sym+".npy")
        assert digest(p)==row.sha256
        np.testing.assert_array_equal(a,np.load(p))
        ok=np.isfinite(a[:,0])
        assert ok.sum()==row.bars
        if ok.any():
            bad=(a[:,5]>a[:,1]*1.0001)|(a[:,5]<a[:,2]*.9999)
            a[bad,5]=np.nan
            current=bars("recent",row.sym)[WINS["qlib"][0]:,:7]
            np.testing.assert_array_equal(a[ok],current[ok])
        results.append(dict(sym=row.sym,bars=int(ok.sum()),sha256=row.sha256))
        Cache['f'].clear()
        if row.Index%100==0:
            print(row.Index,flush=True)
    table=pd.DataFrame(results)
    assert len(table)==529 and table.bars.sum()==13603818
    table.to_csv(HOME/"snapshot_check.csv",index=False)
    print("Qlib source",snapshot.SNAPSHOT,"contracts",len(table),"5min bars",table.bars.sum())

def risk():
    rows=[]
    for tag in ("valid","external","test"):
        for z in pd.read_csv(OUT/f"{tag}.csv").itertuples():
            daily=pd.read_csv(OUT/tag/(z.key+"_daily.csv"))
            q=risk_analysis(daily.net,N=365,freq=None,mode="sum").risk
            np.testing.assert_allclose([q["mean"]*len(daily),q.information_ratio],[z.ret,z.sharpe_daily],atol=1e-10)
            rows.append(dict(tag=tag,key=z.key,**q.to_dict()))
    pd.DataFrame(rows).to_csv(HOME/"qlib_risk.csv",index=False)
    print("Risk comparisons",len(rows))

if __name__=="__main__":
    if "snapshot" in sys.argv:
        check_all()
    if "risk" in sys.argv:
        risk()
