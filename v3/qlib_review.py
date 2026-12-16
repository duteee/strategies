"""Use Qlib's arithmetic-return analytics as an independent cross-check of the futures ledger."""
import importlib.metadata
import json
import numpy as np
import pandas as pd
from qlib.contrib.evaluate import risk_analysis
from common import ROOT, OUT


def check():
    rows=[]
    for r in pd.read_csv(OUT/"final.csv").itertuples():
        result=pd.read_csv(OUT/f"test/{r.key}_daily.csv")
        daily=result.net
        if not r.n:
            assert (daily==0).all()
            rows.append({"key":r.key,"mean":0.})
            continue
        res=risk_analysis(daily,N=365,freq=None,mode="sum").risk
        np.testing.assert_allclose([res["mean"]*len(daily),res.information_ratio],
                                   [r.ret,r.sharpe_daily],rtol=1e-9,atol=1e-10)
        rows.append({"key":r.key,**res.to_dict()})
    pd.DataFrame(rows).to_csv(ROOT/"qlib_risk.csv",index=False)
    versions={k:importlib.metadata.version(k) for k in ("pyqlib","numpy","pandas","lightgbm",
              "scipy","pyarrow","requests","matplotlib","nbconvert","nbformat","nbclient","ipykernel","torch","networkx","fsspec","sympy","mpmath")}
    (ROOT/"requirements.txt").write_text("".join(f"{k}=={v}\n" for k,v in versions.items()),encoding="utf-8")
    print("Qlib arithmetic risk match:",len(rows))


if __name__=="__main__":
    check()
