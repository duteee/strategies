"""Frozen SHA-256 sample of symbol-days and throttled public Binance bookDepth reads."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import threading
import time
import os
import io
import zipfile
import csv
import requests
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"cohort.parquet"
URL="https://data.binance.vision/data/futures/um/daily/bookDepth/"
STORE=ROOT/"zip"
CASE="FIGHTUSDT"
BPS=9
TLS=threading.local()
LOCK=threading.Lock()
NEXT=0.


def permit(pause=0.):
    global NEXT
    while True:
        with LOCK:
            now=time.monotonic()
            if pause:
                NEXT=max(NEXT,now+pause)
                return
            if NEXT<=now:
                NEXT=now+1/BPS
                return
            delay=NEXT-now
        time.sleep(delay)


def get(url):
    if not hasattr(TLS,"session"):
        TLS.session=requests.Session()
    error=""
    for i in range(5):
        try:
            permit()
            r=TLS.session.get(url,timeout=(8,20))
            if r.status_code==404:
                return None
            if r.status_code in (418,429):
                permit(max(30.,float(r.headers.get("Retry-After","30"))))
            r.raise_for_status()
            return r.content
        except (requests.RequestException,ValueError) as e:
            error=str(e)
            if i<4:
                time.sleep(1.5*2**i)
    raise RuntimeError(error)


def sample(sym,day):
    return int(sha256((sym+day).encode("utf8")).hexdigest(),16)%5==0 or sym==CASE


def selection():
    x=pd.read_parquet(SOURCE,columns=["tag","sym","t","date"])
    assert not x.duplicated(["sym","t"]).any()
    assert ((x.tag=="case")==x.sym.eq(CASE)).all()
    x["day"]=x.date.dt.strftime("%Y-%m-%d")
    counts=x.groupby(["tag","sym","day"],as_index=False).size().rename(columns={"size":"events"})
    counts["selected"]=[sample(s,d) for s,d in zip(counts.sym,counts.day)]
    if not (ROOT/"cohort.sha256").exists():
        (ROOT/"cohort.sha256").write_text(sha256(SOURCE.read_bytes()).hexdigest()+"\n", encoding="ascii")
        counts.to_csv(ROOT/"selection.csv",index=False)
    else:
        assert sha256(SOURCE.read_bytes()).hexdigest()==(ROOT/"cohort.sha256").read_text().strip()
        pd.testing.assert_frame_equal(counts,pd.read_csv(ROOT/"selection.csv"))
    return counts[counts.selected]


def bodyfile(s,d):
    return STORE/f"{s}-bookDepth-{d}.zip"


def fetch(s,d):
    f=bodyfile(s,d)
    url=URL+s+"/"+f.name
    try:
        b=f.read_bytes() if f.is_file() else get(url)
        if b is None:
            return "not_archived",0,"",url,""
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            if len(z.namelist())!=1 or z.testzip() is not None:
                raise ValueError("invalid ZIP")
        digest=sha256(b).hexdigest()
        if not f.is_file():
            tmp=f.with_suffix(".part")
            tmp.write_bytes(b)
            os.replace(tmp,f)
        return "ok",len(b),digest,url,""
    except Exception as e:
        return "error",0,"",url,str(e)


def main():
    STORE.mkdir(parents=True,exist_ok=True)
    selected=selection()
    print("sample",len(selected),int(selected.events.sum()),flush=True)
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=12) as pool, (ROOT/"progress.csv").open("w",encoding="utf-8",newline="") as fp:
        futures={pool.submit(fetch,r.sym,r.day):r for r in selected.itertuples()}
        writer=csv.writer(fp)
        writer.writerow(["tag","sym","day","events","status","bytes","sha256","url","error"])
        for i,fut in enumerate(as_completed(futures),start=1):
            r=futures[fut]
            result=fut.result()
            writer.writerow([r.tag,r.sym,r.day,r.events,*result])
            fp.flush()
            if result[0]=="error":
                print(r.sym,r.day,result[-1],flush=True)
            if i%100==0:
                print("archives",i,"seconds",round(time.monotonic()-started),flush=True)
    df=pd.read_csv(ROOT/"progress.csv").sort_values(["tag","sym","day"])
    assert len(df)==len(selected) and not df.duplicated(["sym","day"]).any()
    df.to_csv(ROOT/"manifest.csv",index=False)
    print(df.groupby("status").agg(days=("sym","size"),events=("events","sum"),bytes=("bytes","sum")),flush=True)
    if df.status.eq("error").any():
        raise RuntimeError("Unresolved archive errors")


if __name__=="__main__":
    main()
