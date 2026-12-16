"""Clock-only audit. No strategy or price column is read. All output stays here."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd

if __package__:
    from .causal import compute
else:
    from causal import compute

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]/"v4"
SCHEMA = 7
PERIOD_NAMES = {6:"half_hour", 12:"1h", 24:"2h", 48:"4h", 96:"8h"}
WINDOWS = {
    "prices": ("2021-01-01", "2024-07-01", [
        ("train1", "2021-01-01", "2022-01-01"),
        ("history", "2022-01-01", "2024-07-01")]),
    "recent": ("2024-07-01", "2026-12-14", [
        ("train2", "2024-07-01", "2025-07-01"),
        ("valid", "2025-07-01", "2026-01-01"),
        ("test", "2026-01-01", "2026-12-14")]),
}
CASE = "FIGHTUSDT"
LEADS = (1,2,3,4,6,12,24,48)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_spec():
    for row in (ROOT/"spec.sha256").read_text(encoding="ascii").splitlines():
        expected, name = row.split()
        if sha(ROOT/name) != expected:
            raise RuntimeError(name+" differs from frozen specification")


def tick(day, start):
    return int((pd.Timestamp(day)-pd.Timestamp(start)).days)*288


def windows(panel, sym):
    begin,end,groups = WINDOWS[panel]
    if sym == CASE:
        groups = [("case_before",begin,"2026-11-28"), ("case","2026-11-28",end)]
    return [(k,tick(a,begin),tick(c,begin)) for k,a,c in groups]


def validate_full(r, x):
    """Reference built from observable spans, independent of the prefix-count method."""
    n = len(r)
    ticks = np.flatnonzero(np.isfinite(r))
    assert set(x) == {"last","previous","age","period","eta","stable"}
    assert all(v.shape==(n,) for v in x.values())
    assert x["stable"].dtype == bool
    # Every settlement is visible from the following bar through the next
    # settlement's own bar inclusive. These stops are used only for QA.
    starts = ticks+1
    ends = np.r_[starts[1:],n] if len(ticks) else ticks
    first = int(starts[0]) if len(ticks) else n
    assert all(np.isnan(x[k][:first]).all() for k in ("last","age","previous"))
    if len(ticks):
        count = ends-starts
        assert np.array_equal(x["last"][first:], np.repeat(r[ticks], count))
        back = np.r_[np.nan,r[ticks[:-1]]]
        assert np.array_equal(x["previous"][first:], np.repeat(back,count), equal_nan=True)
        assert np.array_equal(x["age"][first:], np.arange(first,n)-np.repeat(ticks,count))
    gap = np.diff(ticks)
    ok = np.zeros(len(ticks),dtype=bool)
    if len(gap) > 1:
        ok[2:] = (gap[1:]==gap[:-1]) & np.isin(gap[1:], (12,24,48,96))
    ids = np.flatnonzero(ok & (starts<n))
    due = ticks[ids]+gap[ids-1]
    begin = starts[ids]
    stop = np.minimum(ends[ids],due)
    mask = np.zeros(n+1,dtype=np.int32)
    mask[begin]+=1
    mask[stop]-=1
    np.cumsum(mask,out=mask)
    assert np.array_equal(x["stable"],mask[:-1]==1)
    valid = x["stable"]
    assert np.isnan(x["period"][~valid]).all() and np.isnan(x["eta"][~valid]).all()
    assert np.array_equal(x["period"][valid],np.repeat(gap[ids-1], stop-begin))
    assert np.array_equal(x["eta"][valid],np.repeat(due,stop-begin)-np.flatnonzero(valid))
    nxt = np.r_[ticks,n][ids+1]
    return ticks, gap, begin, stop, due, nxt


def per_rate(file, panel):
    a = np.load(file,allow_pickle=False,mmap_mode="r")
    first,last,_ = WINDOWS[panel]
    n = tick(last,first)
    assert a.shape==(n,11) and a.dtype==np.dtype("<f4")
    r = a[:,SCHEMA].copy()
    del a
    assert not np.isinf(r).any()
    x = compute(r)
    ticks,gap,begin,stop,due,nxt = validate_full(r,x)
    sym = file.stem
    case = sym==CASE
    def utc(i):
        return str(pd.Timestamp(first)+pd.Timedelta(minutes=5*int(i)))
    origin = dict(panel=panel, sym=sym, case=case, rows=n, settlements=len(ticks),
                  first=utc(ticks[0]) if len(ticks) else "", last=utc(ticks[-1]) if len(ticks) else "",
                  sha256=hashlib.sha256(r.tobytes()).hexdigest())
    forecasts, alerts, gaps, errors, rates = [],[],[],[],[]
    for window,left,right in windows(panel,sym):
        key = dict(panel=panel,sym=sym,case=case,window=window)
        actual = ticks[(ticks>=left)&(ticks<right)]
        # First issuance from a newly visible observed settlement.
        good = (due>=left)&(due<right)
        target = due[good]
        first_seen = begin[good]
        observed = nxt[good]
        ok = target == observed
        short = observed < target
        late = (observed>target)&(observed<n)
        absent = observed==n
        assert (ok.astype(int)+short+late+absent == 1).all()
        # A signal repeats only until the expected settlement, the first
        # subsequent observable update, or the panel boundary.
        lengths = (stop-begin)[good]
        terminal = (due>=n)&(begin>=left)&(begin<right)
        forecasts.append(dict(**key,settlements=len(actual),issued=len(target),correct=int(ok.sum()),
            early=int(short.sum()),late=int(late.sum()),missing=int(absent.sum()),
            censored=int(terminal.sum()),usable_rows=int(lengths.sum()),
            row_hits=int(lengths[np.isfinite(r[target])].sum()),
            row_censored=int((stop[terminal]-begin[terminal]).sum())))
        for j in np.flatnonzero(~ok):
            errors.append(dict(**key,known=utc(first_seen[j]-1),expected=utc(target[j]),
                realized=utc(observed[j]) if observed[j]<n else "",kind=("early" if short[j] else "late" if late[j] else "missing")))
        for lead in LEADS:
            # A candidate due at q is forecast lead bars in advance only when
            # its purported signal q-lead still belongs to the visibility span.
            i = target-lead
            issued = (i>=first_seen)&(i<stop[good])
            assert (x["eta"][i[issued]]==lead).all()
            eligible = actual[actual>=lead]
            filled = int((x["eta"][eligible-lead]==lead).sum())
            assert filled==np.isfinite(r[target[issued]]).sum()
            alerts.append(dict(**key,lead=lead,issued=int(issued.sum()),actual=len(eligible),hits=filled))
        vals,nums = np.unique(gap[(ticks[1:]>=left)&(ticks[1:]<right)],return_counts=True)
        for v,count in zip(vals,nums):
            gaps.append(dict(**key,bars=v,kind=PERIOD_NAMES.get(int(v),"other"),instances=count))
        # This benchmark never feeds the clock. Zero is a distinct sign.
        prior = x["last"][first_seen[ok]]
        truth = r[target[ok]].astype(float)
        for group,select in [("all", np.ones(len(prior),bool)),("abs_ge_10bp", np.abs(truth)>=.001)]:
            err = (prior[select]-truth[select])*1.e4
            rates.append(dict(**key,group=group,matched=len(err),absolute_bp=float(np.abs(err).sum()),
                              bias_bp=float(err.sum()),same_sign=int((np.sign(prior[select])==np.sign(truth[select])).sum())))
    assert sum(q["settlements"] for q in forecasts)==len(ticks)
    assert sum(q["usable_rows"]+q["row_censored"] for q in forecasts)==int(x["stable"].sum())
    assert sum(q["instances"] for q in gaps) == max(0,len(ticks)-1)
    return origin,forecasts,alerts,gaps,errors,rates

def ratio(a,b):
    return a/b.where(b>0)


def audit():
    verify_spec()
    if not __debug__:
        raise RuntimeError("Run without -O.")
    sources=[]
    containers=[[] for _ in range(5)]
    for panel in WINDOWS:
        files = sorted((BASE/panel).glob("*.npy"))
        assert len(files)=={"prices":302,"recent":667}[panel]
        for idx,file in enumerate(files):
            origin,*rest=per_rate(file,panel)
            sources.append(origin)
            for dest,rows in zip(containers,rest):
                dest.extend(rows)
            if idx%100==0:
                print(panel,idx,flush=True)
    src=pd.DataFrame(sources)
    f,a,g,e,r=[pd.DataFrame(x) for x in containers]
    assert f.settlements.sum()==src.settlements.sum()
    assert f.issued.sum()==f.correct.sum()+len(e)
    def group(table,fields):
        df=table.groupby(fields,sort=False,observed=True,as_index=False).sum(numeric_only=True)
        return df
    def summarize(tab,sub=()):
        info=tab.drop(columns=["case"])
        raw=group(info,["window",*sub])
        united=group(info[~tab["case"]].assign(window="non_case"),["window",*sub])
        return pd.concat([raw,united],ignore_index=True)
    forecasts=summarize(f)
    forecasts["precision"]=ratio(forecasts.correct,forecasts.issued)
    forecasts["recall"]=ratio(forecasts.correct,forecasts.settlements)
    forecasts["row_precision"]=ratio(forecasts.row_hits,forecasts.usable_rows)
    alerts=summarize(a,["lead"])
    alerts["precision"]=ratio(alerts.hits,alerts.issued)
    alerts["recall"]=ratio(alerts.hits,alerts.actual)
    intervals=summarize(g,["kind","bars"])
    rates=summarize(r,["group"])
    rates["mae_bp"]=ratio(rates.absolute_bp,rates.matched)
    rates["mean_error_bp"]=ratio(rates.bias_bp,rates.matched)
    rates["sign_accuracy"]=ratio(rates.same_sign,rates.matched)
    outputs={"sources":src,"forecasts":forecasts,"alerts":alerts,"intervals":intervals,
             "persistence":rates,"errors":e,"by_instrument":f,"alerts_instrument":a,
             "gaps_instrument":g,"rate_instrument":r}
    for name,table in outputs.items():
        path=ROOT/(name+".csv")
        contents=table.to_csv(index=False,lineterminator="\n").encode("utf8")
        if path.exists():
            assert contents==path.read_bytes(),path
        else:
            path.write_bytes(contents)
    print("Inspected",src.rows.sum(),"bars and",src.settlements.sum(),"settlements",flush=True)
    print(forecasts.round(7).to_string(index=False))
    print(rates[rates.window.isin(["test","non_case"])].round(7).to_string(index=False))

if __name__=="__main__":
    audit()
