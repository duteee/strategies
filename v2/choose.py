"""Only validation data allowed here. Mechanism-wise winners include failed diagnostics."""
import json
import pandas as pd
import numpy as np
from data import ROOT, OUT, WINDOWS, DAY, tick, sha
from ledger import plan, replay, describe, daily
from rules import population
from universe_rules import grid, select, FAMILIES
from model import MODEL


def verify(lock):
    for line in (ROOT/lock).read_text(encoding="utf-8").splitlines():
        digest,path=line.split(" ",1)
        if sha(ROOT/path)!=digest:
            raise ValueError("Changed locked file "+path)


def decide(tab):
    rows=[]
    for family in FAMILIES:
        g=tab[tab.family==family]
        eligible=g[g.pass_valid]
        enter=eligible if len(eligible) else g
        row=enter.sort_values(["score","key"],ascending=[False,True]).iloc[0]
        rows.append({k:row[k] for k in ["key","family","hours","spec","pass_valid"]})
    return pd.DataFrame(rows)


def main():
    verify("design.sha256")
    assert [r.record() for r in grid()]==json.loads((ROOT/"expanded_grid.json").read_text(encoding="utf-8"))
    left,right=WINDOWS["valid"]
    split=(tick("2025-10-01")-left)//DAY
    raw=population("valid")
    pred=pd.read_parquet(MODEL/"predictions.parquet")
    assert raw.t.min()>=left and pred.t.max()<right
    assert not any(c.startswith("y") and c[1:].isnumeric() for c in pred.columns)
    rows=[]
    for rule in grid():
        ev=select(pred if rule.family=="model" else raw,rule)
        orders,skips=plan(ev,(left,right),rule.h)
        z,curve,miss=replay("valid",orders,rule.h)
        t=describe(z,curve,miss)
        stressed,scurve,miss2=replay("valid",orders,rule.h,shock=True)
        stress=daily(scurve).sum()
        d=daily(curve)
        q3,q4=d[:split].sum(),d[split:].sum()
        ok=min(t["ret"],stress,q3,q4)>0 and t["n"]>=40 and t["coins"]>=15
        rows.append(dict(**rule.record(),signals=len(ev),planned=len(orders),**skips,**t,stress=stress,miss_stress=len(miss2),
                         bad_stress=int(stressed.anomaly.sum()) if len(stressed) else 0,q3=q3,q4=q4,pass_valid=bool(ok)))
        print(rule.key,len(z),round(t["ret"]*100,3),round(stress*100,3),ok,flush=True)
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"validation.csv",index=False)
    chosen=decide(result)
    dest=OUT/"selected.csv"
    if dest.exists():
        pd.testing.assert_frame_equal(chosen,pd.read_csv(dest),check_dtype=False)
    else:
        chosen.to_csv(dest,index=False)
    print(chosen.to_string(index=False))


if __name__=="__main__":
    main()
