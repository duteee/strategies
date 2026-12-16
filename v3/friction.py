"""Diagnostic decomposition. Keep the approved trade set under each timing model, adjust only base cost."""
from common import *
from panels import NAMES

DEST=OUT/"diagnostics"


def adjust(trade,delta):
    nominal=trade.nominal+trade.p1*trade.qty
    cash=trade.price+trade.funding-trade.fees-delta*nominal
    return np.where(trade.anomaly,np.minimum(-trade.nominal,cash),cash).sum()/ledger.CASH


def main():
    base=pd.read_csv(OUT/"final.csv").set_index("key")
    rows=[]
    for key in NAMES:
        t=pd.read_parquet(OUT/"test"/(key+"_trades.parquet"))
        s=pd.read_parquet(OUT/"test"/(key+"_stress.parquet"))
        main,stress=adjust(t,0.),adjust(s,0.)
        np.testing.assert_allclose([main,stress],base.loc[key,["ret","stress"]].astype(float),atol=1e-10)
        d=pd.read_csv(OUT/"test"/(key+"_daily.csv"))
        months=d.groupby(d.date.str[:7]).net.sum()
        rows.append(dict(key=key,net=main,cost=adjust(t,.001),latency=adjust(s,-.001),both=stress,
                    positive_months=(months>0).sum(),best_month=months.idxmax(),without=main-months.max(),
                    worst_month=months.idxmin(),net_bp=1e4*t.pnl.sum()/t.nominal.sum(),
                    extra_limit=1e4*t.pnl.sum()/(t.nominal+t.p1*t.qty).sum()))
    pd.DataFrame(rows).to_csv(DEST/"friction.csv",index=False)


if __name__=="__main__":
    main()
