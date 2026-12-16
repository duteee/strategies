"""Fetch the confirmed 10% USD-M symbol-days and any necessary preceding days."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from time import monotonic
import csv
import io
import json
import zipfile

import numpy as np
import pandas as pd

from sources import *

GET = Get(10)
COLUMNS = "sym day purpose status origin path bytes sha256 url proof_url proof_hash error".split()


def select(events=EVENTS, days=None):
    x = pd.read_parquet(events, columns=["sym","t","stage"])
    assert not x.duplicated(["sym","t"]).any()
    assert x.t.dtype.kind in "iu" and x.sym.str.fullmatch(r"\w+USDT").all()
    x["d"] = x.t // DAY
    x["day"] = pd.to_datetime(EPOCH_MS+x.d*86400000,unit="ms").dt.strftime("%Y-%m-%d")
    x["cross"] = x.t % DAY < 3
    z = x.groupby(["sym","d","day"], as_index=False, observed=True).agg(
        n=("t","size"), cross=("cross","sum"))
    mask = [s == FIGHT or int(sha256((s+d).encode("utf-8")).hexdigest(),16)%10==0
            for s,d in zip(z.sym,z.day)]
    z = z.loc[mask].reset_index(drop=True)
    ref = pd.read_csv(EVENTS.with_name("days.csv") if days is None else days)
    assert set(zip(z.sym,z.d)) == set(zip(ref.loc[ref["sample"],"sym"],ref.loc[ref["sample"],"day"]))
    assert len(z)>0 and z.n.sum()<=len(x)
    await_days = {(s,d): "event" for s,d in zip(z.sym,z.day)}
    for r in z.loc[z.cross>0].itertuples():
        day = str((pd.Timestamp(r.day)-pd.Timedelta(days=1)).date())
        await_days.setdefault((r.sym, day), "prior")
    return z, await_days


def pin(initial=False):
    events = ROOT/"initial_events.parquet" if initial else EVENTS
    days = ROOT/"initial_days.csv" if initial else EVENTS.with_name("days.csv")
    z, jobs = select(events,days)
    prefix = "" if initial else "final_"
    p = ROOT/(prefix+"sample.json")
    target = ROOT/(prefix+"selection.csv")
    meta = dict(events_sha256=digest(events),days_sha256=digest(days),
                mod=10,days=len(z),events=int(z.n.sum()),files=len(jobs))
    if p.is_file():
        assert json.loads(p.read_text()) == meta
        pd.testing.assert_frame_equal(pd.read_csv(target), z, check_dtype=False)
    else:
        z.to_csv(target, index=False)
        p.write_text(json.dumps(meta,indent=2),encoding="utf-8")
    return jobs


def existing():
    old = pd.concat([pd.read_csv(V3/f, keep_default_na=False) for f in ["manifest.csv","prior_manifest.csv"]])
    return {(r.sym,r.day):(r.sha256,r.bytes) for r in old.itertuples(index=False) if r.status == "ok"}


def fetch(s,d,mode,old,early):
    name = key(s,d).split("/")[-1]
    row = dict.fromkeys(COLUMNS,"")
    row.update(sym=s,day=d,purpose=mode,bytes=0,url=link(s,d))
    try:
        if s in early:
            start, proof, checksum = early[s]
            if not start or d < start:
                row.update(status="before_first" if start else "no_directory", origin="index",
                           proof_url=proof, proof_hash=checksum)
                return row
        if (s,d) in old:
            p = V3 / "zip" / name
            assert p.stat().st_size==old[(s,d)][1] and digest(p)==old[(s,d)][0]
            row.update(status="ok", origin="v3", path=os.path.relpath(p,ROOT).replace("\\","/"),
                       bytes=p.stat().st_size,sha256=old[(s,d)][0])
            return row
        p = ZIP / name
        b = p.read_bytes() if p.is_file() else GET(row["url"],allow404=True)
        if b is None:
            found, proof, checksum = indexed(GET, key(s,d), INDEX/"missing"/(name+".xml"),2)
            if key(s,d) in found:
                raise RuntimeError("CDN 404 but publisher object exists")
            row.update(status="not_archived",origin="index",proof_url=proof,proof_hash=checksum)
            return row
        with zipfile.ZipFile(io.BytesIO(b)) as arc:
            assert len(arc.namelist())==1 and arc.testzip() is None
        if not p.is_file():
            safe_write(p,b)
        row.update(status="ok", origin="v5", path="zip/"+name, bytes=len(b), sha256=sha256(b).hexdigest())
    except Exception as e:
        row.update(status="error",error=repr(e))
    return row


def main(initial=False):
    jobs = pin(initial)
    old = existing()
    ZIP.mkdir(exist_ok=True)
    early = {}
    start = monotonic()
    syms = sorted({s for s,d in jobs if d < "2023-01-01"})
    with ThreadPoolExecutor(42) as pool:
        for s,r in zip(syms,pool.map(lambda sym: first(GET,sym),syms)):
            early[s] = r
        print("Earliest listing probes",len(early),flush=True)
        progress = ROOT/("initial_progress.csv" if initial else "progress_final.csv")
        with progress.open("w",encoding="utf-8",newline="") as fp:
            writer=csv.DictWriter(fp,fieldnames=COLUMNS)
            writer.writeheader()
            pending={pool.submit(fetch,s,d,mode,old,early) for (s,d),mode in jobs.items()}
            for count,f in enumerate(as_completed(pending),start=1):
                row = f.result()
                writer.writerow(row)
                fp.flush()
                if row["error"]:
                    print("error",row["sym"],row["day"],row["error"],flush=True)
                if count%250==0:
                    print(count, "of",len(pending),"seconds",round(monotonic()-start),flush=True)
    m=pd.read_csv(progress,keep_default_na=False)
    assert len(m)==len(jobs) and not m.duplicated(["sym","day"]).any()
    assert not m.status.eq("error").any()
    result = ROOT/("initial_manifest.csv" if initial else "manifest.csv")
    safe_write(result,m.sort_values(["sym","day"]).to_csv(index=False).encode("utf-8"))
    print(m.groupby(["origin","status"]).size(),flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    import sys
    main("--initial" in sys.argv)
