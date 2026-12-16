"""Additional diagnostics only. Account gates remain in run7.py."""
from pathlib import Path
import numpy as np
import pandas as pd

base=Path(__file__).resolve().parent
out=base/"output"
dest=base/"diagnostics"
CASH=100000
def run():
    legs=[]
    adverse=[]
    for tag in ("valid","external","test"):
        for r in pd.read_csv(out/(tag+".csv")).itertuples():
            t=pd.read_parquet(out/tag/(r.key+"_trades.parquet"))
            np.testing.assert_allclose(t.pnl,t.price+t.funding-t.fees-t.penalty,atol=1e-7)
            for side,z in t.groupby("side"):
                legs.append(dict(tag=tag,key=r.key,side=int(side),trades=len(z),wins=(z.pnl>0).mean(),
                       **{k:z[k].sum()/CASH for k in ("price","funding","fees","penalty","pnl")}))
            np.testing.assert_allclose(t.pnl.sum()/CASH,r.ret,atol=1e-10)
            if tag!="test":
                continue
            a=pd.read_parquet(out/"qlib"/(r.key+"_trades.parquet"))
            missing=a.late_loss.isna()
            w=a[missing]
            normal=a.pnl.sum()/CASH
            observed=a.late_loss.sum()/CASH
            missing_cost=(w.pnl+np.maximum(w.nominal,-w.pnl)).sum()/CASH
            assert observed>=0 and missing_cost>=0 and len(w)==r.missing_minutes
            np.testing.assert_allclose([normal,normal-observed-missing_cost],[r.qlib_return,r.minute],atol=1e-11)
            adverse.append(dict(key=r.key,n=len(a),missing=len(w),normal=normal,shift_cost=observed,
                             shifted_with_missing_unchanged=normal-observed,missing_cost=missing_cost,full=r.minute))
    print(len(legs),"legs",len(adverse),"minute scenarios")
    pd.DataFrame(legs).to_csv(dest/"legs.csv",index=False)
    pd.DataFrame(adverse).to_csv(dest/"minute.csv",index=False)
if __name__=="__main__":
    run()
