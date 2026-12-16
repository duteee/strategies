"""Post-hoc capacity test for the withheld case, isolated from all strategy admission paths."""
from context import *
from fit_tree import forecast,LABELS
import book
D=OUT/"diagnostics"


def compare():
    assert (OUT/"final.csv").is_file()
    x=forecast("test")
    case=forecast("case")
    assert not x.sym.eq(CASE).any() and case.sym.eq(CASE).all()
    feed=pd.concat([x,case],ignore_index=True).sort_values(["t","sym"]).reset_index(drop=True)
    l,r=WINS["case"]
    rows=[]
    plans=[]
    for key in LABELS:
        old=pd.read_parquet(OUT/"test"/(key+"_orders.parquet"))
        full,_=book.plan(feed,key,"test")
        pd.testing.assert_frame_equal(old.loc[old.t<l].drop(columns="missed").reset_index(drop=True),
                                      full.loc[full.t<l].reset_index(drop=True),check_exact=True)
        m=full[full.sym==CASE].reset_index(drop=True)
        standalone=pd.read_parquet(OUT/"case"/(key+"_trades.parquet"))
        total=0.
        now=m
        if len(m):
            now,_,miss=book.replay(m,"case",key)
            assert len(miss)+len(now)==len(m)
            if len(now):
                total=now.pnl.sum()
                plans.append(now.assign(key=key))
        occupied=set(zip(old.sym,old.t))-set(zip(full.sym,full.t))
        assert all(i>=l for s,i in occupied)
        row=dict(key=key,signals=int(case[key].gt(0).sum()),alone_n=len(standalone),in_plan=len(m),
                 in_book=len(now),case_only_net=total,old_orders_removed=len(occupied))
        if len(standalone):
            row.update(alone_first=standalone.signal_utc.iloc[0],alone_net=standalone.pnl.sum())
        if len(now):
            v=now.iloc[0]
            row.update(first_signal=v.signal_utc,first_entry=v.entry_start_utc,first_px=v.p0,
                     nominal=v.nominal,first_exit=v.exit_start_utc,exit_px=v.p1,first_pnl=v.pnl)
        rows.append(row)
    pd.DataFrame(rows).to_csv(D/"case_competition.csv",index=False)
    pd.concat(plans,ignore_index=True).to_parquet(D/"case_accepted_orders.parquet",index=False)
    print(pd.DataFrame(rows)[["key","alone_n","in_book","first_signal","first_px","nominal","first_pnl"]].to_string(index=False,float_format=lambda n:f"{n:.6f}"))

if __name__=="__main__":
    compare()
