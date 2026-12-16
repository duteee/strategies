"""Optional small read-ahead for download.py. No manifests or completed ZIPs are modified."""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from collections import Counter
import time
import requests
from catalog import ROOT,MONTHS,fetch
from download import filepath,check

LATEST={'stamp':0,'index':-1}


def active():
    p=ROOT/'manifest.csv'
    changed=p.stat().st_mtime_ns
    if changed!=LATEST['stamp']:
        with p.open('r',encoding='utf-8') as f:
            m=list(csv.reader(f))[-1][1]
        LATEST['index']=MONTHS.index(m)+1
        LATEST['stamp']=changed
    return LATEST['index']


def read_ahead(job):
    s,m,k,*_=job
    file=filepath(s,m,k)
    if MONTHS.index(m)<=active() or file.exists():
        return 'skip'
    try:
        body=fetch.get(fetch.BASE+job[-1])
        if not body:
            return 'unavailable'
        check(job,body)
        if not file.exists():
            tmp=file.with_suffix('.preload')
            tmp.write_bytes(body)
            # Hard-link creation is atomic and fails rather than replacing an existing destination.
            try:
                file.hardlink_to(tmp)
            except FileExistsError:
                assert file.read_bytes()==body
            tmp.unlink()
        return 'cached'
    except Exception as e:
        print('Advisory only',file.name,repr(e),flush=True)
        return 'defer'


def main():
    with (ROOT/'catalog.csv').open(encoding='utf-8') as f:
        jobs=list(csv.reader(f))[1:]
    with ThreadPoolExecutor(6) as pool:
        for j,m in enumerate(MONTHS):
            if j<=active():
                continue
            while j-active()>2:
                time.sleep(1)
            if j<=active():
                continue
            result=Counter(pool.map(read_ahead,[r for r in jobs if r[1]==m]))
            print(m,result,flush=True)


if __name__=='__main__':
    main()
