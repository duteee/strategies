"""Append newly discovered holes in chronological order while monthly verification is active."""
import time
import pandas as pd
from catalog import ROOT,MONTHS
from daily import source,main


def run():
    limit=time.monotonic()+1800
    file=ROOT/'daily_manifest.csv'
    prev=''
    until=time.monotonic()
    while time.monotonic()<limit:
        if file.exists():
            latest=pd.read_csv(ROOT/'quality.csv',usecols=['month']).month.max()
            if latest!=prev:
                old=pd.read_csv(file)
                need=source()
                had=set(zip(old.sym,old.date))
                assert had<=set(need)
                if set(need)!=had:
                    print(latest,len(need)-len(had),'new days',flush=True)
                    main(3)
                    changed=pd.read_csv(file)
                    assert len(changed.merge(old,on=list(old.columns),how='inner'))==len(old)
                else:
                    print(latest,'no new days',flush=True)
                prev=latest
            if latest==MONTHS[-1]:
                break
        time.sleep(5)
    else:
        raise RuntimeError('Timed out before final month')


if __name__=='__main__':
    run()
