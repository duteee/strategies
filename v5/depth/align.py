"""As-of snapshots for 5-minute decisions and historical changes. No outcomes read."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from time import sleep, monotonic
from zipfile import ZipFile
import json
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc

from sources import ROOT, EVENTS, V3, EPOCH_MS, DAY, digest
from fetch import pin

SLOT_MS = 300000
MIN_AGE = 60000
MAX_AGE = 120000
LEVEL = (-1., 1., -5., 5.)
COLUMNS = "d_bid1 d_ask1 d_imb1 d_imb5 d_bid_frac d_ask_frac d_slope d_bid_chg5 d_ask_chg5 d_imb_chg5 d_bid_chg15 d_ask_chg15 d_imb_chg15".split()
EMPTY = np.full((DAY,7),np.nan)
EMPTY.flags.writeable = False
assert EPOCH_MS == np.datetime64("2024-07-01", "ms").astype(np.int64)


def positive_ratio(num,den):
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=den>0)


def freshness(ts,qty,amount):
    """Codes 1,2,4,8 flag a level with no observed update in the past 120 seconds.
    Code 16 denotes no earlier valid timestamp in that window, rather than a frozen side.
    """
    if not len(ts):
        return np.empty(0,dtype=np.int16)
    assert np.all(np.diff(ts)>0)
    changed=(qty[1:]!=qty[:-1])|(amount[1:]!=amount[:-1])
    previous_different=np.full((len(ts),4),-1,dtype=np.int64)
    previous_different[1:]=np.where(changed,ts[:-1,None],-1)
    latest=np.maximum.accumulate(previous_different,axis=0)
    stale=(latest<0)|(ts[:,None]-latest>MAX_AGE)
    status=(stale@np.array([1,2,4,8],dtype=np.int16)).astype(np.int16)
    status[np.r_[True,np.diff(ts)>MAX_AGE]]=16
    return status


def validated(times,percentage,quantity,notional,begin,diagnostics=False):
    """Return complete, two-sided, self-contained near and far snapshots in timestamp order."""
    selected = np.isin(percentage, LEVEL)
    within = (times>=begin)&(times<begin+86400000)
    mask = selected & within
    ts, inv = np.unique(times[mask],return_inverse=True)
    code = np.zeros(mask.sum(),dtype=np.int64)
    for i,k in enumerate(LEVEL):
        code[percentage[mask]==k] = i
    ids = inv * 4 + code
    counts = np.bincount(ids,minlength=len(ts)*4).reshape(-1,4)
    dup = (counts>1).any(axis=1)
    missing = (counts==0).any(axis=1)
    q,v = np.full((2,len(ts),4),np.nan)
    q[inv,code] = quantity[mask]
    v[inv,code] = notional[mask]
    finite = np.isfinite(q).all(axis=1)&np.isfinite(v).all(axis=1)
    sane = ((v>=0)&(q>=0)&((v>0)==(q>0))).all(axis=1)
    nested = ((v[:,2:]>=v[:,:2])&(q[:,2:]>=q[:,:2])).all(axis=1)
    mid = positive_ratio(v,q)
    crossed = (mid[:,0]>mid[:,1]*1.000001)|(mid[:,2]>mid[:,3]*1.000001)
    valid = ~dup & ~missing & finite & sane & nested & ~crossed & (v[:,0]+v[:,1]>0)
    stats = dict(raw_rows=len(times),outside_day=int((selected&~within).sum()),timestamps=len(ts),
                 duplicate=int(dup.sum()),incomplete=int(missing.sum()),crossed=int(crossed.sum()),
                 valid=int(valid.sum()),median_gap_s=float(np.median(np.diff(ts)) / 1000) if len(ts)>1 else np.nan)
    if not diagnostics:
        return ts[valid],v[valid],stats
    flag=freshness(ts[valid],q[valid],v[valid])
    stats["no_history"]=int((flag==16).sum())
    stats["unchanged"]=int(((flag>0)&(flag<16)).sum())
    for i,name in enumerate(("bid1","ask1","bid5","ask5")):
        stats["flat_"+name]=int(((flag&(1<<i))!=0).sum())
        # Daily counts are diagnostics only. Never use them to suppress earlier quotes.
        stats["distinct_"+name]=len(np.unique(v[~dup&~missing&finite,i]))
    return ts[valid],v[valid],stats,flag


def asof(ts,values,decision):
    """Newest valid snapshot in [decision-120s, decision-60s], including both ends."""
    out = np.full((len(decision),5),np.nan)
    if not len(ts):
        return out
    assert np.all(np.diff(ts)>0)
    pos = np.searchsorted(ts,decision-MIN_AGE,side="right")-1
    row = np.flatnonzero(pos>=0)
    row = row[ts[pos[row]]>=decision[row]-MAX_AGE]
    out[row,0] = ts[pos[row]]
    out[row,1:] = values[pos[row]]
    return out


def screened(ts,values,decision,flag):
    """Reject a stale latest quote; never search back to a now-discredited older quote."""
    raw=asof(ts,values,decision)
    out=np.full((len(raw),7),np.nan)
    out[:,:5]=raw
    out[:,5]=raw[:,0]
    rows=np.flatnonzero(np.isfinite(raw[:,0]))
    out[rows,6]=flag[np.searchsorted(ts,raw[rows,0])]
    out[out[:,6]>0,:5]=np.nan
    return out


def read_day(r):
    marker=(r.sym,r.day)
    info=dict(sym=r.sym,day=r.day,status=r.status)
    if r.status != "ok":
        assert r.status in ("before_first","no_directory","not_archived")
        return marker,EMPTY,info
    p = (ROOT/r.path).resolve()
    assert p.parent in ((ROOT/"zip").resolve(),(V3/"zip").resolve())
    assert p.name==f"{r.sym}-bookDepth-{r.day}.zip"
    blob=p.read_bytes()
    assert len(blob)==r.bytes and sha256(blob).hexdigest()==r.sha256
    with ZipFile(BytesIO(blob)) as archive:
        assert len(archive.namelist())==1
        raw=archive.read(archive.namelist()[0])
    options=pc.ConvertOptions(column_types=dict(timestamp=pa.timestamp("ms"),percentage=pa.float64(),
                                                depth=pa.float64(),notional=pa.float64()))
    frame=pc.read_csv(BytesIO(raw),read_options=pc.ReadOptions(use_threads=False),convert_options=options)
    assert frame.column_names == ["timestamp","percentage","depth","notional"]
    times=frame["timestamp"].to_numpy().astype("datetime64[ms]").astype(np.int64)
    begin=np.datetime64(r.day,"ms").astype(np.int64)
    ts,v,quality,flag=validated(times,frame["percentage"].to_numpy(),frame["depth"].to_numpy(),
                               frame["notional"].to_numpy(),begin,diagnostics=True)
    decisions=begin+SLOT_MS*(np.arange(DAY)+1)
    bank=screened(ts,v,decisions,flag)
    return marker,bank,dict(**info,**quality,slots=int(np.isfinite(bank[:,0]).sum()),
                            raw_slots=int(np.isfinite(bank[:,5]).sum()))


def transform(now,prev5,prev15):
    _,b,a,bb,aa = now.T
    near,far=b+a,bb+aa
    imb=positive_ratio(b-a,near)
    cols=dict(d_bid1=b,d_ask1=a,d_imb1=imb,d_imb5=positive_ratio(bb-aa,far),
              d_bid_frac=positive_ratio(b,bb),d_ask_frac=positive_ratio(a,aa),
              d_slope=np.log(positive_ratio(far,near))/np.log(5.))
    for n,old in [(5,prev5),(15,prev15)]:
        ob,oa=old[:,1],old[:,2]
        cols[f"d_bid_chg{n}"]=np.log1p(b)-np.log1p(ob)
        cols[f"d_ask_chg{n}"]=np.log1p(a)-np.log1p(oa)
        cols[f"d_imb_chg{n}"]=imb-positive_ratio(ob-oa,ob+oa)
    stats=pd.DataFrame(cols)
    assert list(stats)==COLUMNS and not np.isinf(stats.to_numpy()).any()
    return stats


def source_events():
    x=pd.read_parquet(EVENTS,columns=["sym","t","stage"])
    x["d"]=x.t//DAY
    selected=pd.read_csv(ROOT/"final_selection.csv")
    keys=set(zip(selected.sym,selected.d))
    take=np.fromiter(((s,d) in keys for s,d in zip(x.sym,x.d)),dtype=bool)
    z=x.loc[take].reset_index(drop=True)
    assert len(z)==selected.n.sum() and not z.duplicated(["sym","t"]).any()
    return z


def attach(z,bank):
    keys=z.sym.to_numpy()
    t=z.t.to_numpy(dtype=np.int64)
    decision=EPOCH_MS+SLOT_MS*(t+1)
    clocks=z[["sym","t","stage"]].copy()
    clocks["decision_ms"]=decision
    data=[]
    for lag,field,suffix in ((0,"d_asof",""),(1,"asof5","5"),(3,"asof15","15")):
        days,slot=np.divmod(t-lag,DAY)
        days=(np.datetime64("2024-07-01")+days.astype("timedelta64[D]")).astype(str)
        quotes=np.stack([bank[(s,d)][k] for s,d,k in zip(keys,days,slot)])
        age=decision-lag*SLOT_MS-quotes[:,0]
        valid=np.isfinite(quotes[:,0])
        assert np.all((age[valid]>=MIN_AGE)&(age[valid]<=MAX_AGE))
        clocks[field]=pd.array(quotes[:,0],dtype="Int64")
        clocks["raw_asof"+suffix]=pd.array(quotes[:,5],dtype="Int64")
        clocks["flag"+suffix]=pd.array(quotes[:,6],dtype="Int16")
        data.append(quotes[:,:5])
    result=z[["sym","t"]].copy()
    result["d_asof"]=clocks.d_asof
    result["d_ok"]=clocks.d_asof.notna()
    result=pd.concat([result,transform(*data)],axis=1)
    assert result.loc[~result.d_ok,COLUMNS].isna().all().all()
    return result,clocks


def bank_inputs(follow):
    seen={}
    bank={}
    quality={}
    until=monotonic()+3600.
    manifest=ROOT/"manifest.csv"
    with ThreadPoolExecutor(3) as pool:
        while True:
            done=manifest.is_file()
            if not done and not follow:
                raise RuntimeError("Final manifest pending")
            paths=[manifest] if done else [ROOT/"initial_progress.csv",ROOT/"progress_final.csv"]
            for path in paths:
                if not path.is_file():
                    continue
                blob=path.read_bytes()
                blob=blob[:blob.rfind(b"\n")+1]
                if not blob:
                    continue
                rows=pd.read_csv(BytesIO(blob),keep_default_na=False)
                assert not rows.duplicated(["sym","day"]).any()
                todo=[]
                for r in rows.itertuples(index=False):
                    if r.status=="error":
                        if done:
                            raise RuntimeError(f"Missing input {r.sym} {r.day}")
                        continue
                    k=(r.sym,r.day)
                    fresh=(r.status,r.sha256)
                    if k not in seen or seen[k]!=fresh:
                        todo.append(r)
                        seen[k]=fresh
                for k,a,q in pool.map(read_day,todo):
                    bank[k]=a
                    quality[k]=q
                if todo:
                    print("Validated symbol-days",len(quality),flush=True)
            if done:
                expected=pin()
                assert set(zip(rows.sym,rows.day))==set(expected)
                assert all(expected[(r.sym,r.day)]==r.purpose for r in rows.itertuples())
                return bank,pd.DataFrame([quality[k] for k in sorted(expected)])
            if monotonic()>until:
                raise TimeoutError("Waited an hour for final manifest")
            sleep(10.)


def main():
    books,quality=bank_inputs("--follow" in sys.argv)
    quality.to_csv(ROOT/"quality.csv",index=False)
    z=source_events()
    result,clocks=attach(z,books)
    result.to_parquet(ROOT/"features.parquet",index=False)
    clocks.to_parquet(ROOT/"clocks.parquet",index=False)
    spec=dict(keys=["sym","t"],audit=["d_asof","d_ok"],features=COLUMNS,
              min_age_ms=MIN_AGE,max_age_ms=MAX_AGE,history_ms=MAX_AGE,events_sha256=digest(EVENTS))
    (ROOT/"fields.json").write_text(json.dumps(spec,indent=2),encoding="utf-8")
    audit=pd.DataFrame(dict(year=pd.to_datetime(EPOCH_MS+z.t*SLOT_MS,unit="ms").dt.year,
                      case=z.sym.eq("FIGHTUSDT"),stage=z.stage,ok=result.d_ok,
                      raw=clocks.raw_asof.notna(),stale=clocks.flag.between(1,15).fillna(False),
                      no_prior=clocks.flag.eq(16).fillna(False),
                      chg5=result.d_bid_chg5.notna(),chg15=result.d_bid_chg15.notna()))
    stats=audit.groupby(["year","case","stage"]).agg(rows=("ok","size"),raw=("raw","sum"),
                                      stale=("stale","sum"),no_prior=("no_prior","sum"),now=("ok","sum"),
                                      chg5=("chg5","sum"),chg15=("chg15","sum")).reset_index()
    stats.to_csv(ROOT/"coverage.csv",index=False)
    print(stats.groupby(["year","case"])[["rows","now","chg5","chg15"]].sum(),flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main()
