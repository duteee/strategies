"""Read only the public historical directories. Do not infer the 2021 universe from current contracts."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from functools import partial
import csv
import sys
from hashlib import sha256

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'v2'/'ext'))
import fetch
sys.path.pop(0)
MONTHS=tuple(f'{2021+i//12}-{i%12+1:02d}' for i in range(42))
RAW=ROOT/'raw'


def write(name,columns,rows):
    file=ROOT/name
    temp=file.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='') as f:
        out=csv.writer(f)
        out.writerow(columns.split())
        out.writerows(rows)
    if name in ('catalog.csv','universe.csv') and file.exists():
        if sha256(file.read_bytes()).digest()!=sha256(temp.read_bytes()).digest():
            raise RuntimeError('A prior catalog exists and differs. Compare the temporary file separately.')
    temp.replace(file)


def main():
    futures=fetch.dirs('klines/')
    rates=fetch.dirs('fundingRate/')
    groups=sorted({'fundingRate/'+s[0] for s in rates})
    groups+=['klines/'+s+'/5m/' for s in futures]
    print(len(futures),'bar directories',len(rates),'funding directories',flush=True)
    jobs=[]
    with ThreadPoolExecutor(12) as pool:
        reqs=[pool.submit(fetch.objects,g,MONTHS) for g in groups]
        for i,task in enumerate(as_completed(reqs),1):
            jobs.extend(task.result())
            if i%150==0:
                print(i,'of',len(reqs),'prefixes',len(jobs),'objects',flush=True)
    jobs.sort(key=lambda r:(r[1],r[0],r[2]))
    assert len(jobs)==len({r[:3] for r in jobs})
    assert tuple(sorted({r[1] for r in jobs}))==MONTHS
    cohort=sorted({r[:2] for r in jobs},key=lambda r:(r[1],r[0]))
    write('universe.csv','sym month',cohort)
    write('catalog.csv','sym month field size etag key',jobs)
    print(len(jobs),'objects',len(cohort),'contract months',sum(k[3] for k in jobs)//10**6,'MB',flush=True)


if __name__=='__main__':
    main()
