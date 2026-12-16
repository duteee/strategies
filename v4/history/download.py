"""Download official monthly archives in calendar order. Each published batch is atomic."""
from concurrent.futures import ThreadPoolExecutor
from catalog import ROOT,RAW,MONTHS,write,fetch
import csv
from hashlib import sha256,md5
import io
from pathlib import Path
import random
import time
import zipfile

FIELDS='sym month field bytes sha256 status header'


def filepath(s,m,f):
    return RAW/f/(s+'-'+m+'.zip')


def check(item,body):
    sym,month,field,size,etag,key=item
    assert int(size)==len(body)
    assert len(etag)==32 and md5(body).hexdigest()==etag, 'Unverified ETag'
    with zipfile.ZipFile(io.BytesIO(body)) as src:
        expected=key.rsplit('/',1)[1][:-4]+'.csv'
        assert src.namelist()==[expected],src.namelist()
        data=src.read(expected)
        assert len(data)>0
        first=data.split(b'\n',1)[0].decode('utf-8-sig').strip().split(',')
        assert len(first)==(12 if field=='5m' else 3),first[:1]
        header=int(not first[0].isdigit())
        if header:
            assert first[0] in ('open_time','calc_time'),first[0]
    return header


def obtain(item):
    sym,month,field,size,etag,key=item
    p=filepath(sym,month,field)
    for i in range(3):
        try:
            body=p.read_bytes() if p.exists() else fetch.get(fetch.BASE+key)
            if not body:
                raise ValueError('404 for an enumerated object')
            header=check(item,body)
            if not p.exists():
                p.with_suffix('.part').write_bytes(body)
                p.with_suffix('.part').replace(p)
            return sym,month,field,len(body),sha256(body).hexdigest(),'ok',header
        except Exception as exc:
            if p.exists() or i==2:
                print('Failed',sym,month,field,repr(exc),flush=True)
                return sym,month,field,0,'','error',-1
            time.sleep(i+1+random.random())


def main():
    for k in ('5m','fundingRate'):
        (RAW/k).mkdir(parents=True,exist_ok=True)
    with (ROOT/'catalog.csv').open(encoding='utf-8') as f:
        catalog=list(csv.reader(f))[1:]
    print('Plan',len(catalog),'archives',sum(int(r[3]) for r in catalog)//10**6,'MB',flush=True)
    start=time.monotonic()
    output=[]
    with ThreadPoolExecutor(14) as pool:
        for month in MONTHS:
            jobs=[row for row in catalog if row[1]==month]
            rows=list(pool.map(obtain,jobs))
            output.extend(rows)
            write('manifest.csv',FIELDS,output)
            dt=time.monotonic()-start
            print(month,len(output),'of',len(catalog),round(dt,2),'s',round(len(output)/dt,2),'per sec',
                  sum(r[5]!='ok' for r in output),'failures',flush=True)
    if any(r[5]!='ok' for r in output):
        raise ValueError('Unverified archives present')


if __name__=='__main__':
    main()
