"""Optional bounded opposite-end consumer. It stops before the primary consumer and leaves permanent attribution to source.py."""
from source import *
def extra(workers=24):
    jobs=pd.read_csv(ROOT/"plan.csv")
    total=len(jobs)
    latest=0
    count=0
    start=time.monotonic()
    with (ROOT/"secondary.csv").open("a",encoding="utf8",newline="") as log,ThreadPoolExecutor(workers) as pool:
        wr=csv.writer(log)
        while True:
            with (ROOT/"progress.csv").open("rb") as r:
                primary=sum(1 for _ in r)
            # Reserve a margin to avoid overlapping active writes. Primary also reuses all complete downloads.
            if primary+count+1400>=total: break
            batch=jobs.iloc[::-1].iloc[count:count+240]
            for v in as_completed([pool.submit(fetch,r) for r in batch.itertuples()]):
                wr.writerow(v.result())
                count+=1
            log.flush()
            print(primary,count,'elapsed',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__': extra()