"""Download and verify historical USD-M archives, ordered by month."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import csv
import hashlib
import io
import time
import zipfile
from fetch import BASE,ROOT,MONTHS,write,get


def task(row):
    sym,month,field,size,etag,key = row
    target = ROOT/field/f'{sym}-{month}.zip'
    try:
        if target.exists():
            data = target.read_bytes()
        else:
            data = get(BASE+key)
        if not data:
            raise ValueError('404')
        if len(data)!=int(size):
            raise ValueError('Size differs '+str(len(data))+' vs '+size)
        if len(etag)==32 and hashlib.md5(data).hexdigest()!=etag:
            raise ValueError('ETag differs')
        expected = key.split('/')[-1][:-4]+'.csv'
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if z.namelist()!=[expected] or z.testzip() is not None:
                raise ValueError('Invalid zip member or CRC')
        if not target.exists():
            target.with_suffix('.tmp').write_bytes(data)
            target.with_suffix('.tmp').replace(target)
        return (*row[:3],len(data),hashlib.sha256(data).hexdigest(),'ok')
    except Exception as exc:
        print('Error',row[:3],repr(exc),flush=True)
        return (*row[:3],0,'',repr(exc))


def run(workers):
    for f in ['5m','fundingRate']:
        (ROOT/f).mkdir(exist_ok=True)
    with (ROOT/'catalog.csv').open(encoding='utf-8') as fp:
        rows = list(csv.reader(fp))[1:]
    out = []
    started = time.monotonic()
    print('Plan',len(rows),'objects',sum(int(r[3]) for r in rows)//10**6,'MB',flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for m in MONTHS:
            jobs = [pool.submit(task,r) for r in rows if r[1]==m]
            for j in as_completed(jobs):
                out.append(j.result())
                if len(out)%250==0:
                    print('Progress',len(out),'of',len(rows),m,
                          round(time.monotonic()-started,1),'s',sum(r[3] for r in out)//10**6,'MB',flush=True)
            write('manifest.csv','sym month field bytes sha256 status',sorted(out))
            print('End',m,len(out),round(time.monotonic()-started,1),'s',
                  'errors',sum(x[5]!='ok' for x in out),flush=True)
    if any(x[5]!='ok' for x in out):
        raise ValueError('Not all objects validated')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=12)
    run(p.parse_args().workers)
