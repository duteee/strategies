"""Conditional accounting only: attribute the already simulated trades to terminal and realized tails."""
from context import *
from fit_tree import LABELS
D=OUT/"diagnostics"


def counts():
    rows=[]
    for tag in ("valid","external","test"):
        x=pd.read_parquet(D/f"{tag}_labelled.parquet")
        for key in LABELS:
            orders=pd.read_parquet(OUT/tag/f"{key}_trades.parquet")
            z=orders.merge(x[["sym","t","ret","stopped"]],on=["sym","t"],how="left",validate="one_to_one")
            assert len(z)==len(orders)
            w=x[x[key].gt(0)&x.ret.notna()]
            for level in (.20,.5):
                good=z.ret.ge(level)
                selected=w.ret.ge(level)
                realized=z.pnl/z.nominal
                attained=realized.ge(level)
                rows.append(dict(tag=tag,key=key,threshold=level,signals=len(w),terminal=int(selected.sum()),
                            orders=len(z),unknown=int(z.ret.isna().sum()),filled=int(good.sum()),
                            protected=int((good&z.early).sum()),positive=int((good&(realized>0)).sum()),
                            realized_given_terminal=int((good&attained).sum()),realized=int(attained.sum()),
                            net_given_terminal=z.loc[good,'pnl'].sum()/100000,
                            rest=z.loc[~good,'pnl'].sum()/100000,account=z.pnl.sum()/100000,
                            down20=int(realized.le(-.2).sum()),selected_stops=int((selected&w.stopped.eq(1)).sum())))
    f=pd.DataFrame(rows)
    np.testing.assert_allclose(f.net_given_terminal+f.rest,f.account,atol=1e-12)
    f.to_csv(D/"realization.csv",index=False)
    print(f[(f.tag=="test")&(f.threshold==.5)&f.key.isin(["Direct","Large","Temporal","Split"])].round(5).to_string(index=False))

if __name__=="__main__":
    counts()
