"""Locate and fetch original Binance USD-M premiumIndexKlines, when V4 contract quote turnover is positive."""
from pathlib import Path
import csv, hashlib, io, os, time, re, sys, zipfile, threading
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
V4=ROOT.parents[1]/"v4"
SRC={"history": ("prices","2021-01-01","2024-07-01"),"recent": ("recent","2024-07-01","2026-12-14")}
BASE="https://data.binance.vision/data/futures/um/"
TLS=threading.local()
STEP=300000
def sha(f):
    with f.open('rb') as h:
        return hashlib.file_digest(h,'sha256').hexdigest()
def plan():
    rows=[]
    for key,(sub,a,b) in SRC.items():
        dates=pd.date_range(a,b,inclusive="left",freq="5min")
        periods=dates[:].to_series().iloc[::288].dt.strftime("%Y-%m-%d")
        periods=np.where(periods<"2026-12",periods.str[:7],periods)
        periods,lo=np.unique(periods,return_index=True)
        lo=288*lo
        hi=np.r_[lo[1:],len(dates)]
        for r in pd.read_csv(V4/sub/"quality.csv").itertuples():
            p=V4/sub/(r.sym+".npy")
            v=np.load(p,mmap_mode="r")
            assert v.shape==(len(dates),11)
            ok=np.isfinite(v[:,4])&(v[:,4]>0)
            active=np.add.reduceat(ok.astype(np.int64),lo)
            for i in np.flatnonzero(active):
                dd=periods[i]
                mode="daily" if len(dd)>7 else "monthly"
                fname=f"{r.sym}-5m-{dd}.zip"
                url=f"{BASE}{mode}/premiumIndexKlines/{r.sym}/5m/{fname}"
                rows.append(dict(src=key,sym=r.sym,period=dd,lo=lo[i],hi=hi[i],n=active[i],url=url,file=f"zip/{key}/{fname}"))
    frame=pd.DataFrame(rows)
    assert frame.file.is_unique
    frame.to_csv(ROOT/"plan.csv",index=False)
    print(frame.groupby(["src",frame.period.str.len()]).n.agg(["sum","count"]),flush=True)
    return frame
def session():
    if not hasattr(TLS,'http'):
        TLS.http=requests.Session()
    return TLS.http
def fetch(row):
    path=ROOT/row.file
    if path.exists():
        return row.file,"ok",path.stat().st_size,sha(path),0
    err="unknown"
    for j in range(5):
        try:
            r=session().get(row.url,timeout=(8,21))
            if r.status_code==404:
                return row.file,"absent",0,"",j+1
            if r.status_code in (418,429):
                time.sleep(max(15.,float(r.headers.get("Retry-After",20))))
                err=str(r.status_code)
                continue
            r.raise_for_status()
            body=r.content
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                assert len(z.namelist())==1
                assert z.namelist()[0]==path.with_suffix('.csv').name
            tmp=path.with_suffix('.part')
            tmp.write_bytes(body)
            tmp.replace(path)
            return row.file,"ok",len(body),hashlib.sha256(body).hexdigest(),j+1
        except Exception as exc:
            err=type(exc).__name__+":"+str(exc)[:120]
            time.sleep(.3+.5*j)
    return row.file,err,0,"",5
def main(n):
    for key in SRC:
        (ROOT/"zip"/key).mkdir(exist_ok=True,parents=True)
    f=pd.read_csv(ROOT/"plan.csv") if (ROOT/"plan.csv").exists() else plan()
    start=time.monotonic()
    total,fail,absent=0,0,0
    with (ROOT/"progress.csv").open("a",encoding="utf8",newline="") as log, ThreadPoolExecutor(n) as pool:
        wr=csv.writer(log)
        tasks=[pool.submit(fetch,r) for r in f.itertuples()]
        for i,v in enumerate(as_completed(tasks),1):
            rec=v.result()
            wr.writerow(rec)
            total+=rec[2]
            fail+=rec[1] not in ("absent","ok")
            absent+=rec[1]=="absent"
            if i%125==0 or i==len(tasks) or i in (10,40):
                log.flush()
                elapsed=time.monotonic()-start
                print(i,len(tasks),'s',round(elapsed,2),'perSec',round(i/elapsed,2),'MB',round(total/1e6),'failed',fail,'absent',absent,flush=True)
    obs=pd.read_csv(ROOT/"progress.csv",names=["file","status","bytes","sha256","attempts"]).drop_duplicates("file",keep="last")
    f.merge(obs,on="file",how="left",validate="one_to_one").to_csv(ROOT/"manifest.csv",index=False)
if __name__=="__main__": main(int(sys.argv[1]))