"""Freeze, then evaluate selected representatives, independent segments and FIGHT case audit."""
from pathlib import Path
import json
import itertools
import sys
import numpy as np
import pandas as pd
import market, inference
from data import ROOT, DATA, OUT, CASE, WINDOWS, DAY, sha, tick, date, bars, VW
from ledger import CASH, describe, plan, replay, daily, weeks
from rules import population
from universe_rules import grid, select
from model import forecast, MODEL
from choose import verify, decide

TRIALS=OUT/"replays"
LOCK="evaluation.sha256"
WINDOWS["case"]=(tick("2026-11-28"),WINDOWS["test"][1])


def seal():
    verify("design.sha256")
    all_rules=grid()
    trial=pd.read_csv(OUT/"validation.csv")
    chosen=pd.read_csv(OUT/"selected.csv")
    assert list(trial.key)==[r.key for r in all_rules]
    pd.testing.assert_frame_equal(decide(trial),chosen,check_dtype=False)
    files=[ROOT/"design.sha256",ROOT/"evaluate.py",OUT/"selected.csv",OUT/"validation.csv",
           MODEL/"cuts.json",MODEL/"frozen144.txt",MODEL/"frozen288.txt",MODEL/"folds.csv"]
    for tag in ["init","train","valid","test"]:
        files+=[DATA/tag/p for p in ("inputs.csv","quality.csv","events.parquet")]
    files.append(DATA/"test/case.parquet")
    lock=ROOT/LOCK
    text="".join(sha(p)+" "+p.relative_to(ROOT).as_posix()+"\n" for p in files)
    if not lock.exists():
        lock.write_text(text,encoding="utf-8")
    verify(LOCK)
    print("Locked",sha(lock),flush=True)


def test_rule(tag,rule,candidates):
    win=WINDOWS[tag]
    h=rule.h
    events=candidates[(candidates.t>=win[0])&(candidates.t<win[1])].reset_index(drop=True)
    orders,skips=plan(events,win,h)
    z,curve,miss=replay(tag,orders,h,case=tag=="case")
    stress,other,miss2=replay(tag,orders,h,shock=True,case=tag=="case")
    path=TRIALS/tag
    path.mkdir(parents=True,exist_ok=True)
    report=describe(z,curve,miss)
    if tag not in ("qlib","case"):
        report["worst_min"]=np.nan
        report["lost_mark"]=np.nan
    report.update(key=rule.key,window=tag,signals=len(events),planned=len(orders),**skips,
                  stress=daily(other).sum(),stress_dd=other.drawdown.min(),stress_missed=len(miss2),
                  stress_over=int((stress.share>1).sum()) if len(stress) else 0,
                  stale_btc=int(z.bench_stale.sum()) if len(z) else 0)
    d=pd.DataFrame({"date":date(np.arange(*win,DAY)),"net":daily(curve),"btc_net":daily(curve,"btc_net"),
                    "stress":daily(other)})
    d.to_csv(path/f"{rule.key}_daily.csv",index=False)
    z.to_parquet(path/f"{rule.key}_trades.parquet",index=False)
    stress.to_parquet(path/f"{rule.key}_stress.parquet",index=False)
    orders["miss"]=list(zip(orders.sym,orders.t))
    missed,missed2=set(miss),set(miss2)
    orders["miss_stress"]=orders.miss.isin(missed2)
    orders["miss"]=orders.miss.isin(missed)
    assert orders.miss.sum()==len(miss) and orders.miss_stress.sum()==len(miss2)
    orders.to_parquet(path/f"{rule.key}_orders.parquet",index=False)
    if tag=="test":
        curve["stress_pnl"]=other.pnl
        curve.to_parquet(path/f"{rule.key}_5m.parquet",index=False)
    return report,z,curve


def case_audit(selected):
    window=WINDOWS["case"]
    case=population("case",case=True)
    case.to_csv(OUT/"fight_events.csv",index=False)
    pred=forecast(case)
    # Cross-sectional ranks need other names at the same decision time.
    peers=population("case")
    allcase=pd.concat([peers,case],ignore_index=True).sort_values(["t","sym"])
    rows=[]
    for rule in selected:
        src=pred if rule.family=="model" else (allcase if rule.family=="cross" else case)
        ev=select(src,rule)
        ev=ev[ev.sym==CASE]
        rec,z,_=test_rule("case",rule,ev)
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT/"case.csv",index=False)
    anchor=WINDOWS["test"][0]-7*DAY
    f=bars("test",CASE)[window[0]-anchor:window[1]-anchor]
    pd.DataFrame(dict(utc=date(np.arange(*window)+1),high=f[:,1],low=f[:,2],close=f[:,3],
                      quote=f[:,4])).to_csv(OUT/"fight_bars.csv",index=False)


def run():
    verify("design.sha256")
    verify(LOCK)
    factors=market.build("test")
    factors.to_csv(OUT/"market.csv")
    table=pd.read_csv(OUT/"selected.csv")
    chosen={row.key:bool(row.pass_valid) for row in table.itertuples()}
    rules=[rule for rule in grid() if rule.key in chosen]
    assert len(rules)==len(chosen)==8
    x=population("test")
    pred=forecast(x)
    pred[["sym","t","pred144","pred288","cut144","cut288"]].to_parquet(OUT/"forecast.parquet",index=False)
    rows=[]
    detail=[]
    books={}
    for rule in rules:
        ev=select(pred if rule.family=="model" else x,rule)
        summary,z,curve=test_rule("test",rule,ev)
        assert not len(z) or CASE not in set(z.sym)
        detail.append(summary.copy())
        books[rule.key]=z
        summary.update(market.regress(daily(curve),factors) | {"factor_n":int(factors.usable.sum())})
        # n is trades in the main table, factor_n is the regression observation count.
        summary["n"]=len(z)
        summary.update(inference.evaluate(z,curve))
        for tag in ("early","qlib"):
            rec,_,_=test_rule(tag,rule,ev)
            summary[tag+"_return"]=rec["ret"]
            if tag=="qlib":
                summary.update(minute=rec["worst_min"],missing_minutes=rec["lost_mark"])
            detail.append(rec)
        summary.update(family=rule.family,pass_valid=chosen[rule.key])
        rows.append(summary)
        print("Evaluated",rule.key,flush=True)
    final=pd.DataFrame(rows)
    final["holm"]=inference.holm(final.raw)
    final["bonferroni_all"]=np.minimum(1.,len(grid())*final.raw)
    overlap=[]
    for a,b in itertools.combinations(books,2):
        match=inference.near_overlap(books[a],books[b])
        overlap.append((a,b,match))
    pd.DataFrame(overlap,columns=["a","b","fraction"]).to_csv(OUT/"overlap.csv",index=False)
    kept=[]
    failed={}
    for r in final.itertuples():
        bad=inference.gate(r)
        if r.over_volume>0 or r.stress_over>0:
            bad.append("大于整根成交额")
        if not bad:
            if any(inference.near_overlap(books[k],books[r.key])>.5 for k in kept):
                bad.append("同币同向机会重叠")
            else:
                kept.append(r.key)
        failed[r.key]=" / ".join(bad)
    final["failed"]=final.key.map(failed)
    final["passed"]=final.key.isin(kept)
    final.to_csv(OUT/"final.csv",index=False)
    pd.DataFrame(detail).to_csv(OUT/"windows.csv",index=False)
    (OUT/"accepted.json").write_text(json.dumps(kept),encoding="utf-8")
    print(final[["key","n","coins","ret","stress","minute","raw","holm","passed"]].to_string(index=False))
    case_audit(rules)


if __name__=="__main__":
    if sys.argv[1:]==["--seal"]:
        seal()
    else:
        run()
