"""Fetch only quote history needed for the lag of UTC 00:05 decisions.

No additional candidate event enters the sample. Prior-day helper files are
strictly disjoint from the frozen main manifest and can download in parallel.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import csv
import pandas as pd
import download as d


def helpers():
    x=pd.read_parquet(d.SOURCE,columns=["tag","sym","t","date"])
    x=x.loc[x.t%288==0].copy()
    x["day"]=x.date.dt.strftime("%Y-%m-%d")
    cohort=d.selection()
    keys=set(zip(cohort.sym,cohort.day))
    sample=x.merge(cohort[["tag","sym","day"]],on=["tag","sym","day"],validate="1:1")
    sample["day"]=(sample.date-pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    sample=sample[[k not in keys for k in zip(sample.sym,sample.day)]]
    assert not sample.duplicated(["sym","day"]).any()
    return sample.sort_values(["tag","sym","day"])


def main():
    d.BPS=2
    tasks=helpers()
    print("prior quote files",len(tasks),flush=True)
    dest=d.ROOT/"prior_progress.csv"
    with ThreadPoolExecutor(max_workers=4) as pool,dest.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["tag","sym","day","status","bytes","sha256","url","error"])
        jobs={pool.submit(d.fetch,r.sym,r.day):r for r in tasks.itertuples()}
        for i,job in enumerate(as_completed(jobs),1):
            r=jobs[job]
            info=job.result()
            w.writerow([r.tag,r.sym,r.day,*info])
            f.flush()
            if i%100==0: print(i,flush=True)
    result=pd.read_csv(dest).sort_values(["tag","sym","day"])
    result.to_csv(d.ROOT/"prior_manifest.csv",index=False)
    print(result.status.value_counts())
    if result.status.eq("error").any():
        raise RuntimeError("Unresolved prior-history errors")


if __name__=="__main__":
    main()
