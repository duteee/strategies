"""Sample the minute provider afresh, verify the complete locked V3 hash list and V4 Qlib accounting."""
import importlib.metadata
import qlib
from qlib.data import D
from qlib.data.cache import H as QCache
from qlib.contrib.evaluate import risk_analysis
from base import *
import snapshot

def check():
    qlib.init(provider_uri=str(snapshot.SNAPSHOT),kernels=1,dataset_cache=None,expression_cache=None)
    minutes=pd.DatetimeIndex(D.calendar(freq="1min"))
    assert minutes.equals(pd.date_range("2026-09-15",periods=90*1440,freq="min"))
    prior=pd.read_csv(V3/"snapshot_check.csv")
    assert len(prior)==529
    rows=[]
    origin=WINS["qlib"][0]
    for r in prior.itertuples():
        p=V2/"local"/(r.sym+".npy")
        assert digest(p)==r.sha256
        y=np.load(p)
        active=np.isfinite(y[:,0])
        assert active.sum()==r.bars
        if active.any():
            data=bars("recent",r.sym)[origin:,:7]
            bad=(y[:,5]>y[:,1]*1.0001)|(y[:,5]<y[:,2]*.9999)
            y[bad,5]=np.nan
            np.testing.assert_array_equal(y[active],data[active])
        if r.sym==CASE or r.Index%19==0:
            x=D.features([r.sym],snapshot.FIELDS,freq="1min").droplevel("instrument")
            assert x.index.is_unique
            fresh=snapshot.aggregate(x.reindex(minutes).to_numpy(dtype=np.float32))
            np.testing.assert_array_equal(fresh,np.load(p))
            QCache["f"].clear()
            rows.append(r.sym)
    (ROOT/"qlib_sample.json").write_text(json.dumps(dict(total=len(prior),bars=int(prior.bars.sum()),direct=rows),
                                         indent=2,ensure_ascii=False),encoding="utf-8")
    print("Provider samples",len(rows),"V4 execution arrays",len(prior),int(prior.bars.sum()),flush=True)


def risk():
    rows=[]
    for tag in ("valid","test","external"):
        f=pd.read_csv(OUT/(("validation" if tag=="valid" else tag)+".csv"))
        for r in f.itertuples():
            x=pd.read_csv(OUT/tag/(r.key+"_daily.csv")).net
            res=risk_analysis(x,N=365,freq=None,mode="sum").risk
            np.testing.assert_allclose([res["mean"]*len(x),res.information_ratio],[r.ret,r.sharpe_daily],atol=1e-9)
            rows.append(dict(tag=tag,key=r.key,**res.to_dict()))
    pd.DataFrame(rows).to_csv(ROOT/"qlib_risk.csv",index=False)
    print("Qlib comparisons",len(rows),flush=True)


if __name__=="__main__":
    versions=["pyqlib","numpy","pandas","scipy","lightgbm","xgboost","scikit-learn","pyarrow",
              "matplotlib","requests","nbformat","nbclient","nbconvert","ipykernel"]
    (ROOT/"requirements.txt").write_text("".join(v+"=="+importlib.metadata.version(v)+"\n" for v in versions))
    if "check" in sys.argv:
        check()
    if "risk" in sys.argv:
        risk()
