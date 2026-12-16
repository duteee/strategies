"""Build 5m research bars and one-minute execution diagnostics from the specified Qlib snapshot."""
import os
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from ext.exclusions import EXCLUDE

HERE = Path(__file__).resolve().parent
SNAPSHOT = Path(os.environ.get("BINANCE_QLIB", r"D:\stock\data\qlib_data\binance_data\futures_20261215_021342_233521"))
LOCAL = HERE/"local"
FIELDS = ["$open","$high","$low","$close","$amount","$volume"]


def aggregate(x):
    v = (np.isfinite(x).all(1) & (x[:,:4] > 0).all(1) & (x[:,4:] >= 0).all(1)
         & (x[:,1] >= np.maximum(x[:,0],x[:,3])) & (x[:,2] <= np.minimum(x[:,0],x[:,3])))
    g = x.reshape(-1,5,6)
    volume = g[:,:,5].astype(float).sum(1)
    amount = g[:,:,4].astype(float).sum(1)
    delayed_q = amount-g[:,0,4]+np.r_[g[1:,0,4], np.nan]
    delayed_v = volume-g[:,0,5]+np.r_[g[1:,0,5], np.nan]
    with np.errstate(divide='ignore',invalid='ignore'):
        avg = np.where(volume>0,amount/volume,np.nan)
        late = np.where((delayed_v>0) & np.r_[v[5::5],False],delayed_q/delayed_v,np.nan)
    # Empty minutes can carry a stale last price outside the actual five-minute range.
    active=g[:,:,5]>0
    idx=np.arange(len(g))
    op=g[idx,active.argmax(axis=1),0]
    hi=np.where(active,g[:,:,1],-np.inf).max(1)
    lo=np.where(active,g[:,:,2],np.inf).min(1)
    hi=np.where(volume>0,hi,g[:,4,3])
    lo=np.where(volume>0,lo,g[:,4,3])
    bars = np.column_stack([op,hi,lo,g[:,4,3],amount,avg,late]).astype('float32')
    bars[~v.reshape(-1,5).all(1)] = np.nan
    return bars


def main():
    import qlib
    from qlib.data import D
    from qlib.data.cache import H
    LOCAL.mkdir(exist_ok=True)
    qlib.init(provider_uri=str(SNAPSHOT), kernels=1, expression_cache=None, dataset_cache=None)
    calendar = pd.DatetimeIndex(D.calendar(freq="1min"))
    assert calendar.equals(pd.date_range("2026-09-15", periods=90*1440, freq="min"))
    ids = D.list_instruments(D.instruments("all"), freq="1min", as_list=True)
    syms = sorted(s for s in ids if s.endswith("USDT") and s not in EXCLUDE)
    rows = []
    for i,s in enumerate(syms):
        frame = D.features([s], FIELDS, freq="1min").droplevel("instrument")
        assert frame.index.is_unique and frame.index.isin(calendar).all()
        bars = aggregate(frame.reindex(calendar).to_numpy(dtype=np.float32))
        file = LOCAL/(s+".npy")
        np.save(file,bars)
        good = np.flatnonzero(np.isfinite(bars[:,0]))
        rows.append((s,len(good),len(bars)-len(good),sha256(file.read_bytes()).hexdigest()))
        H["f"].clear()
        if i%100==0:
            print(i, "of",len(syms),flush=True)
    pd.DataFrame(rows,columns=["sym","bars","absent","sha256"]).to_csv(LOCAL/"snapshot.csv",index=False)
    print("Qlib done",len(rows),flush=True)


if __name__ == "__main__":
    main()
