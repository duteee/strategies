"""Cross-check a deterministic sample against published per-ZIP CHECKSUM documents."""
import argparse
import time
import requests
import pandas as pd
from download import ROOT, CDN, path, tasks, cohort, digest


def selection():
    # One first archive for each calendar month and first/last case days, independent of values.
    jobs=tasks(cohort())
    first={}
    for s,d in jobs:
        first.setdefault(d[:7],(s,d))
    case=[k for k in jobs if k[0]=='FIGHTUSDT']
    return sorted(set([*first.values(),case[0],case[-1]]),key=lambda u:(u[1],u[0]))


def check(wait):
    cache=ROOT/'checksums'
    cache.mkdir(exist_ok=True)
    session=requests.Session()
    rows=[]
    for s,d in selection():
        f=path(s,d)
        proof=cache/(f.name+'.CHECKSUM')
        deadline=time.monotonic()+1300
        while not f.exists() and wait and time.monotonic()<deadline:
            time.sleep(3)
        if not f.exists():
            raise FileNotFoundError(f)
        if not proof.exists():
            for i in range(5):
                try:
                    time.sleep(1)
                    r=session.get(CDN+s+'/'+proof.name,timeout=(8,18))
                    if r.status_code in (429,418):
                        time.sleep(max(30,int(r.headers.get('Retry-After',30))))
                        continue
                    r.raise_for_status()
                    published,name=r.text.strip().split()
                    if published!=digest(f.read_bytes()) or name.lstrip('*')!=f.name:
                        raise ValueError('Official hash differs: '+f.name)
                    proof.write_bytes(r.content)
                    break
                except requests.RequestException:
                    if i==4:
                        raise
                    time.sleep(i+1)
        h,name=proof.read_text(encoding='ascii').strip().split()
        assert h==digest(f.read_bytes()) and name.lstrip('*')==f.name
        rows.append(dict(sym=s,date=d,sha256=h,source=CDN+s+'/'+proof.name))
        print(s,d,'ok',flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'official.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    check(p.parse_args().wait)
