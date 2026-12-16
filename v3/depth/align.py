"""Lagged 5-minute book-depth features from public symbol-day snapshots.

All timestamps are UTC. A completion at S may use the last complete and
internally consistent quote at or before S-60s, never older than S-120s.
Use the same decision rule for S-300s, including cross-midnight history.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse
import io
import time

import numpy as np
import pandas as pd

import download as src

ROOT=src.ROOT
EPOCH=pd.Timestamp("2024-07-01")
DAY=288
DELAY=60
MAX_AGE=120
# Binance supplies cumulative levels. The negative percentage is below mid.
LEVELS=(-1.,1.,-5.,5.)
NAMES=("bid1","ask1","bid5","ask5")
EMPTY=np.full((DAY,5),np.nan)


def quotes(raw,day):
    """Validate each timestamp independently. Never carry a level across snapshots."""
    nraw=len(raw)
    frame=raw[raw.percentage.isin(LEVELS)].copy()
    frame["ts"]=pd.to_datetime(frame.timestamp,format="ISO8601",utc=True).dt.tz_localize(None)
    ts=frame.ts.to_numpy(dtype="datetime64[ns]")
    try:
        if not np.array_equal(ts.astype("datetime64[s]").astype("datetime64[ns]"),ts):
            raise ValueError(f"Unexpected timestamp precision on {day}")
    except OverflowError as e:
        raise ValueError("Out-of-bounds timestamp") from e
    begin=int(np.datetime64(day,"s").astype(np.int64))
    frame["sec"]=ts.astype("datetime64[s]").astype(np.int64)
    within=(frame.sec>=begin)&(frame.sec<begin+86400)
    len_out=int((~within).sum())
    frame=frame[within]
    dup=frame.duplicated(["sec","percentage"],keep=False)
    conflicts=frame.loc[dup,"sec"].unique()
    frame=frame[~frame.sec.isin(conflicts)]
    if frame.empty:
        return EMPTY.copy(),dict(raw_rows=nraw,levels_outside_day=len_out,ticks=len(conflicts),
                                 duplicate_ticks=len(conflicts),incomplete=0,crossed=0,
                                 valid_ticks=0,median_gap_s=np.nan)
    # Explicit column order prevents the newer 0.2% field changing the sign convention.
    x=frame.pivot(index="sec",columns="percentage",values=["notional","depth"]).sort_index()
    values=x["notional"].reindex(columns=LEVELS).to_numpy(dtype=float)
    base=x["depth"].reindex(columns=LEVELS).to_numpy(dtype=float)
    ts=x.index.to_numpy(dtype=np.int64)
    finite=np.isfinite(values).all(axis=1)&np.isfinite(base).all(axis=1)
    sane=(values>=0).all(axis=1)&(base>=0).all(axis=1)&((values>0)==(base>0)).all(axis=1)
    nested=((values[:,2:]>=values[:,:2]).all(axis=1)&(base[:,2:]>=base[:,:2]).all(axis=1))
    depth_ok=(values[:,0]+values[:,1])>0
    px=np.divide(values,base,out=np.full_like(values,np.nan),where=base>0)
    # Verify the sign implied by the cumulative notional / quantity on both sides.
    crossed=((px[:,0]>px[:,1]*1.000001)|(px[:,2]>px[:,3]*1.000001))
    good=finite&sane&nested&depth_ok&~crossed
    summary=dict(raw_rows=nraw,levels_outside_day=len_out,ticks=len(ts)+len(conflicts),
                 duplicate_ticks=len(conflicts),incomplete=int((~finite).sum()),
                 crossed=int(crossed.sum()),valid_ticks=int(good.sum()),
                 median_gap_s=float(np.median(np.diff(ts))) if len(ts)>1 else np.nan)
    values,ts=values[good],ts[good]
    signal=begin+(np.arange(DAY)+1)*300
    return align_ticks(signal,ts,values),summary


def align_ticks(signal,ts,quotes):
    out=np.full((len(signal),5),np.nan)
    loc=np.searchsorted(ts,signal-DELAY,side="right")-1
    eligible=np.flatnonzero(loc>=0)
    valid=eligible[signal[eligible]-ts[loc[eligible]]<=MAX_AGE]
    out[valid,0]=ts[loc[valid]]
    out[valid,1:]=quotes[loc[valid]]
    return out


def reduce_archive(r):
    if r.status=="not_archived":
        return (r.sym,r.day),EMPTY,dict(sym=r.sym,day=r.day,status=r.status,valid_ticks=0)
    if r.status!="ok":
        raise ValueError(f"Archive error {r.sym} {r.day}")
    blob=src.bodyfile(r.sym,r.day).read_bytes()
    if sha256(blob).hexdigest()!=r.sha256 or len(blob)!=r.bytes:
        raise ValueError(f"Archive mismatch {r.sym} {r.day}")
    raw=pd.read_csv(io.BytesIO(blob),compression="zip",usecols=["timestamp","percentage","depth","notional"])
    a,summary=quotes(raw,r.day)
    return (r.sym,r.day),a,dict(sym=r.sym,day=r.day,status=r.status,**summary)


def inputs(follow=False):
    files=["manifest.csv","prior_manifest.csv"]
    current=["progress.csv","prior_progress.csv"]
    seen={}
    books={}
    quality=[]
    until=time.monotonic()+30*60
    with ThreadPoolExecutor(max_workers=3) as pool:
        while True:
            done=all((ROOT/file).exists() for file in files)
            if not done and not follow:
                raise FileNotFoundError("Run download.py and prior.py first")
            sources=files if done else current
            paths=[ROOT/file for file in sources if (ROOT/file).is_file()]
            if not paths:
                if time.monotonic()>until:
                    raise TimeoutError("No input manifests")
                time.sleep(4)
                continue
            available=pd.concat([pd.read_csv(p,keep_default_na=False) for p in paths],ignore_index=True)
            assert not available.duplicated(["sym","day"]).any()
            new=[]
            for r in available.itertuples(index=False):
                key=(r.sym,r.day)
                if key in seen:
                    assert seen[key]==(r.status,r.sha256)
                    continue
                new.append(r)
                seen[key]=(r.status,r.sha256)
            for key,a,info in pool.map(reduce_archive,new):
                books[key]=a
                quality.append(info)
                if len(books)%250==0:
                    print("checked archives",len(books),flush=True)
            if done:
                assert len(books)==len(available)
                return books,pd.DataFrame(quality).sort_values(["sym","day"])
            if time.monotonic()>until:
                raise TimeoutError("Archive downloads not complete")
            time.sleep(4)


def assemble(books):
    x=pd.read_parquet(src.SOURCE,columns=["tag","sym","date","t"])
    x["day"]=x.date.dt.strftime("%Y-%m-%d")
    selected=src.selection()
    events=x.merge(selected[["tag","sym","day"]],on=["tag","sym","day"],validate="many_to_one")
    events=events.sort_values(["t","sym"]).reset_index(drop=True)
    assert len(events)==selected.events.sum() and not events.duplicated(["t","sym"]).any()
    n=len(events)
    now=np.full((n,5),np.nan)
    old=np.full((n,5),np.nan)
    slot=events.t.to_numpy()%DAY
    for (sym,day),loc in events.groupby(["sym","day"],sort=False).indices.items():
        x=books[(sym,day)]
        i=slot[loc]
        now[loc]=x[i]
        positive=(i>0)
        old[loc[positive]]=x[i[positive]-1]
        if not positive.all():
            prior=str(np.datetime64(day,"D")-np.timedelta64(1,"D"))
            old[loc[~positive]]=books[(sym,prior)][-1]
    events["signal_utc"]=EPOCH+pd.to_timedelta((events.t+1)*5,unit="min")
    signal=events.signal_utc.to_numpy(dtype="datetime64[s]").astype("int64")
    for a,prefix,s in [(now,"depth",signal),(old,"depth_prev",signal-300)]:
        events[prefix+"_utc"]=pd.to_datetime(a[:,0],unit="s")
        events[prefix+"_age_s"]=s-a[:,0]
        good=events[prefix+"_utc"].notna()
        events[prefix+"_ok"]=good
        assert events.loc[good,prefix+"_age_s"].between(DELAY,MAX_AGE).all()
    for i,name in enumerate(NAMES,start=1):
        events[name]=now[:,i]
        positive=(now[:,i]>0)&(old[:,i]>0)
        ratio=np.divide(now[:,i],old[:,i],where=positive,out=np.full(n,np.nan))
        events["dlog_"+name]=np.log(ratio)
    for level,k in [(1,1),(5,3)]:
        def imbalance(z):
            return (z[:,k]-z[:,k+1])/(z[:,k]+z[:,k+1])
        im=imbalance(now)
        events[f"imb{level}"]=im
        events[f"dimb{level}"]=im-imbalance(old)
        assert events.loc[events.depth_ok,f"imb{level}"].abs().le(1).all()
    return events.drop(columns=["day","date"])


def main(follow=False):
    books,quality=inputs(follow)
    quality.to_csv(ROOT/"daily_quality.csv",index=False)
    z=assemble(books)
    z.to_parquet(ROOT/"aligned.parquet",index=False)
    check=z.assign(changes=z.dimb1.notna(),positive_both=(z.bid1>0)&(z.ask1>0))
    coverage=check.groupby("tag").agg(rows=("sym","size"),symbols=("sym","nunique"),current=("depth_ok","sum"),
        delta=("changes","sum"),two_sided=("positive_both","sum"),youngest=("depth_age_s","min"),
        median_age=("depth_age_s","median"),oldest=("depth_age_s","max"))
    coverage.to_csv(ROOT/"coverage.csv")
    print(coverage.to_string())
    case=check[check.tag.eq("case")].copy()
    assert case.sym.eq(src.CASE).all()
    case["date"]=EPOCH+pd.to_timedelta(case.t//DAY,unit="D")
    daily=case.groupby("date").agg(events=("sym","size"),usable=("depth_ok","sum"),changes=("changes","sum"),
        median_bid1=("bid1","median"),median_ask1=("ask1","median"),median_imb1=("imb1","median"),
        median_imb5=("imb5","median"),median_age_s=("depth_age_s","median"))
    daily.to_csv(ROOT/"fight_daily.csv")
    print("FIGHTUSDT dates",len(daily))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--follow",action="store_true")
    main(p.parse_args().follow)
