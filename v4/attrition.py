"""Attribute missed entries in pre-defined windows to logged reservations. Descriptive only."""
from base import *
from learn import read_scores

D=OUT/"diagnostics"


def assess(f,k):
    s=f[f[k]>0].copy()
    s["score"]=s[k]
    s=s.sort_values(["t","score","sym"],ascending=[True,False,True])
    logs=pd.read_parquet(OUT/"test"/(k+"_orders.parquet"))
    tr=pd.read_parquet(OUT/"test"/(k+"_trades.parquet"))
    planned={(r.sym,r.t):bool(r.missed) for r in logs.itertuples()}
    sold={(r.sym,r.t):r.leave for r in tr.itertuples()}
    seats={}
    rows=[]
    for b in s.itertuples():
        key=(b.sym,b.t)
        seats={sym:start for sym,start in seats.items() if start+DAY+3>b.t}
        if b.t+DAY+3>=WINS["test"][1]:
            reason="boundary"
        elif b.sym in seats:
            pos=sold.get((b.sym,seats[b.sym]))
            reason="same_open" if pos is not None and pos>=b.t else "same_reserved"
        elif len(seats)>=ledger.SLOTS:
            reason="all_slots"
        elif key in planned:
            reason="no_fill" if planned[key] else "entered"
            seats[b.sym]=b.t
        else:
            assert min(500.,45/max(b.vol288,.06),.005*b.amount,.005*b.depth)<25
            reason="minimum"
        assert (reason in ("entered","no_fill"))==(key in planned)
        rows.append(dict(sym=b.sym,t=b.t,reason=reason))
    data=pd.DataFrame(rows)
    groups={sym:r for sym,r in data.groupby("sym")}
    src=pd.read_csv(D/"entry_times.csv")
    matched=src[(src.key==k)&src.selected]
    hist=[]
    for e in matched.itertuples():
        a=groups[e.sym]
        bucket=a[a.t.between(e.t,e.end)]
        assert len(bucket)>0 and (bucket.reason=="entered").any()==e.fill
        reason="on_time" if e.strict else "late" if e.fill else bucket.reason.iloc[0]
        hist.append(dict(key=k,sym=e.sym,t=e.t,first=int(bucket.t.iloc[0]),events=len(bucket),status=reason))
    return pd.DataFrame(hist)


if __name__=="__main__":
    x=read_scores("test")
    tab=pd.concat([assess(x,k) for k in ["E","G"]])
    tab.to_csv(D/"attrition.csv",index=False)
    print(pd.crosstab(tab.key,tab.status))
