"""Finalize V5 depth provenance after the frozen event revision and verify publisher checksums."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import sleep, monotonic
import csv
from io import BytesIO
import sys

import pandas as pd

from fetch import pin, fetch, existing, GET, COLUMNS
from sources import FIGHT, ROOT, V3, INDEX, key, first, safe_write


def original(expected,follow):
    until = monotonic()+3600
    full = ROOT/"initial_manifest.csv"
    progress = ROOT/"initial_progress.csv"
    while True:
        if full.is_file():
            m = pd.read_csv(full,keep_default_na=False)
        elif progress.is_file():
            x = progress.read_bytes()
            m = pd.read_csv(BytesIO(x[:x.rfind(b"\n")+1]),keep_default_na=False)
        else:
            m = None
        if m is not None and len(m)==len(expected):
            assert set(zip(m.sym,m.day))==set(expected)
            return m
        if not follow or monotonic()>until:
            raise RuntimeError("Initial downloads not complete")
        sleep(4.)


def check_one(r,prior):
    lookup=(r.sym,r.day)
    url = r.url+".CHECKSUM"
    if lookup in prior and prior[lookup] == r.sha256:
        return r.sym,r.day,"v3",url,r.sha256
    p = ROOT/"checksums"/(key(r.sym,r.day).split("/")[-1]+".CHECKSUM")
    if not p.is_file():
        raw = GET(url)
        safe_write(p,raw)
    pub = p.read_bytes().decode("utf-8").split()[0].lower()
    assert pub==r.sha256,(lookup,pub,r.sha256)
    return r.sym,r.day,"v5",url,pub


def reconcile():
    old = pin(initial=True)
    jobs = pin()
    assert len(jobs)==15802 and len(old)==15799 and set(old)<=set(jobs)
    extras=set(jobs)-set(old)
    assert extras=={("ARBUSDT","2026-12-09"),("SUIUSDT","2026-12-01"),("TRUMPUSDT","2026-12-12")}
    m=original(old,"--follow" in sys.argv)
    syms=sorted({s for s,d in jobs if d<"2023-01-01"})
    seen={s:first(GET,s) for s in syms}
    starts=pd.DataFrame([(s,*v) for s,v in seen.items()],columns=["sym","first_day","url","index_sha256"])
    starts.to_csv(ROOT/"first_dates.csv",index=False)
    assert ((starts.first_day=="")|(starts.first_day>="2023-01-01")).all()
    carry=m[m.status!="error"].copy()
    missing=set(jobs)-set(zip(carry.sym,carry.day))
    prior=existing()
    with ThreadPoolExecutor(10) as pool:
        append=list(pool.map(lambda k: fetch(*k,jobs[k],prior,seen),sorted(missing)))
    x=pd.concat([carry,pd.DataFrame(append,columns=COLUMNS)],ignore_index=True)
    assert not x.status.eq("error").any(),x.loc[x.status=="error",["sym","day","error"]].head()
    x["purpose"]=[jobs[(s,d)] for s,d in zip(x.sym,x.day)]
    x=x.sort_values(["sym","day"]).reset_index(drop=True)
    assert not x.duplicated(["sym","day"]).any() and len(x)==len(jobs)
    safe_write(ROOT/"manifest.csv",x.to_csv(index=False).encode("utf-8"))
    print(x.groupby(["purpose","status","origin"]).size(),flush=True)
    old_pub=pd.read_csv(V3/"publisher_checks.csv")
    pub={(r.sym,r.day):r.published_sha256 for r in old_pub.itertuples()}
    todo=[r for r in x.itertuples(index=False) if r.status=="ok" and
          (r.sym==FIGHT or (r.sym,r.day) in extras or
           int(sha256(("V5-depth-check-"+key(r.sym,r.day)).encode()).hexdigest(),16)%128==0)]
    with ThreadPoolExecutor(12) as pool:
        checks=list(pool.map(lambda r:check_one(r,pub),todo))
    verified=pd.DataFrame(checks,columns=["sym","day","origin","url","publisher_sha256"])
    assert len(verified)==len(todo)
    verified.to_csv(ROOT/"publisher.csv",index=False)
    print("Publisher matches",len(todo),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    reconcile()
