"""Independently reload the user's Qlib provider and check every constituent at 5m resolution."""
import io
import qlib
from qlib.data import D
from qlib.data.cache import H
from common import *
import snapshot


def main():
    path=snapshot.SNAPSHOT
    assert path.is_dir()
    qlib.init(provider_uri=str(path),kernels=1,expression_cache=None,dataset_cache=None)
    dates=pd.DatetimeIndex(D.calendar(freq="1min"))
    assert dates.equals(pd.date_range('2026-09-15',periods=90*1440,freq='min'))
    symbols=D.list_instruments(D.instruments("all"),freq="1min",as_list=True)
    syms=sorted(s for s in symbols if s.endswith("USDT") and s not in snapshot.EXCLUDE)
    manifest=pd.read_csv(V2/"local/snapshot.csv").set_index("sym")
    quality=pd.read_csv(V2/"data/test/quality.csv").set_index("sym")
    assert syms==manifest.index.tolist()
    rows=[]
    start=WINS["qlib"][0]-history.start("test")
    for n,s in enumerate(syms):
        x=D.features([s],snapshot.FIELDS,freq='1min').droplevel("instrument")
        assert x.index.is_unique and x.index.isin(dates).all()
        z=snapshot.aggregate(x.reindex(dates).to_numpy(dtype=np.float32))
        buf=io.BytesIO()
        np.save(buf,z)
        checksum=sha256(buf.getvalue()).hexdigest()
        assert checksum==manifest.loc[s,"sha256"]==digest(V2/"local"/(s+".npy"))
        mask=np.isfinite(z[:,0])
        assert mask.sum()==manifest.loc[s,"bars"]
        if s in quality.index:
            base=history.bars("test",s)[start:,:7]
            assert mask.sum()==quality.loc[s,"qlib"]
            bad=(z[:,5]>z[:,1]*1.0001)|(z[:,5]<z[:,2]*.9999)
            z[bad,5]=np.nan
            np.testing.assert_array_equal(z[mask],base[mask])
        else:
            assert not mask.any()
        rows.append(dict(sym=s,bars=int(mask.sum()),sha256=checksum))
        H["f"].clear()
        if n%100==0:
            print(n,len(syms),flush=True)
    df=pd.DataFrame(rows)
    assert df.bars.sum()==quality.qlib.sum()
    df.to_csv(ROOT/"snapshot_check.csv",index=False)
    print("All Qlib hashes and execution arrays match",len(rows),int(df.bars.sum()),flush=True)


if __name__=="__main__":
    main()
