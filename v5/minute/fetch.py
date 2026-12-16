"""One-minute USD-M K-line snapshots. Public archive only. Safe to resume."""
import argparse, csv, datetime as dt, hashlib, os, re, threading, time, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from sample import ROOT, RAW, selected, plan, lookup as path

def jobs():
    rows=selected()
    queue,mapping=plan(rows)
    print('sample',len(rows),'days',len(mapping),'extra',sum(v[1] for v in mapping.values()),flush=True)
    with (ROOT/'mapping.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sym','day','period','extra'])
        w.writerows((s,d,p,e) for (s,d),(p,e) in mapping.items())
    return queue

local=threading.local()
lock=threading.Lock()
next_ok=0.
def delay(secs):
    global next_ok
    with lock:
        next_ok=max(next_ok,time.monotonic()+secs)
def permit():
    global next_ok
    while True:
        with lock:
            pause = next_ok-time.monotonic()
            if pause<=0:
                next_ok=time.monotonic()+0.035
                return
        time.sleep(pause)
def one(key):
    s,p,extra=key
    folder='monthly' if len(p)==7 else 'daily'
    name=f'{s}-1m-{p}'
    target=path(s,p)
    temp=(RAW/target.name).with_suffix('.part')
    url=f'https://data.binance.vision/data/futures/um/{folder}/klines/{s}/1m/{name}.zip'
    base=[s,p,extra,url]
    if target.parent!=RAW and not target.exists(): raise RuntimeError(target)
    if not hasattr(local,'http'):
        local.http=requests.Session()
    for i in range(5):
        try:
            if target.exists():
                with zipfile.ZipFile(target) as z:
                    if z.namelist()!=[name+'.csv']: raise ValueError(z.namelist())
                    info=z.infolist()[0]
                    with z.open(info) as f: head=f.read(1)
                return base+['cached',target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest(),'',hex(info.CRC),int(not head.isdigit()),'',i]
            if target.parent!=RAW: raise RuntimeError(target)
            permit()
            with local.http.get(url,stream=True,timeout=(8,30)) as response:
                code=response.status_code
                if code==404: return base+['missing',0,'','','','','',i]
                if code in (418,429,503): delay(max(20.,float(response.headers.get('Retry-After',30.))))
                response.raise_for_status()
                sha=hashlib.sha256()
                md=hashlib.md5()
                with temp.open('wb') as fp:
                    for block in response.iter_content(131072):
                        sha.update(block); md.update(block); fp.write(block)
                etag=response.headers.get('etag','').strip('"')
                if re.fullmatch('[0-9a-f]{32}',etag) and md.hexdigest()!=etag: raise ValueError('etag mismatch')
                with zipfile.ZipFile(temp) as z:
                    if z.namelist()!=[name+'.csv']: raise ValueError(z.namelist())
                    info=z.infolist()[0]
                    with z.open(info) as f: head=f.read(1)
                    if not head.isdigit() and head!=b'o': raise ValueError(head)
                temp.replace(target)
                return base+['ok',target.stat().st_size,sha.hexdigest(),etag,hex(info.CRC),int(not head.isdigit()),response.headers.get('last-modified',''),i]
        except Exception as e:
            last=f'{type(e).__name__} {e}'
            if temp.exists(): temp.unlink()
            time.sleep(min(12,1.8**i))
    return base+['error '+last,0,'','','','','',5]

FIELDS='sym,period,extra,url,status,bytes,sha256,etag,crc32,header,last_modified,retries'.split(',')
def run(workers):
    RAW.mkdir(exist_ok=True)
    queue=jobs()
    with (ROOT/'requests.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sym','period','extra'])
        w.writerows(queue)
    manifest=ROOT/'manifest.csv'
    known={}
    if manifest.exists():
        with manifest.open(encoding='utf8',newline='') as f:
            for row in csv.DictReader(f):
                if row['status'] in ('ok','cached','missing') and (row['status']=='missing' or path(row['sym'],row['period']).exists()):
                    known[row['sym'],row['period']]=row
    remaining=[k for k in queue if k[:2] not in known]
    print('start',dt.datetime.now(),len(queue),len(remaining),workers,flush=True)
    started=time.monotonic()
    total=0
    with manifest.open('a',encoding='utf8',newline='') as f, ThreadPoolExecutor(workers) as pool:
        out=csv.writer(f)
        if f.tell()==0: out.writerow(FIELDS)
        all_pending=[pool.submit(one,k) for k in remaining]
        for n,task in enumerate(as_completed(all_pending),1):
            row=task.result()
            out.writerow(row)
            total+=row[5]
            if row[4] not in ('ok','cached'): print('unavailable',row[:3],row[4],flush=True)
            if n%50==0 or n in (1,10,len(remaining)):
                elapsed=time.monotonic()-started
                print(dt.datetime.now().strftime('%H:%M:%S'),row[1],n,'of',len(remaining),'rate',round(n/elapsed,2),'MB/s',round(total/elapsed/1e6,2),'ETA_min',round((len(remaining)-n)*elapsed/n/60,1),flush=True)
                f.flush()
    print('end',dt.datetime.now(),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=18)
    run(parser.parse_args().workers)
