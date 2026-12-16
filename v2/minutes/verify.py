"""Validate S3 ETags independently and recompute every VWAP using integer time and decimal costs."""
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
from hashlib import md5,sha256
import io
import json
import zipfile
from supplement_minute import HERE,ROOT,RAW,MIN,MS,sha,pd,np
from ext.fetch import get,LIST,ET


def catalog(sym):
    prefix=f'data/futures/um/daily/klines/{sym}/1m/{sym}-1m-2026-'
    doc=ET.fromstring(get(LIST,{'prefix':prefix}))
    assert doc.findtext('{*}IsTruncated')=='false'
    return {c.findtext('{*}Key'):c.findtext('{*}ETag').strip('"') for c in doc.findall('{*}Contents')
            if c.findtext('{*}Key').endswith('.zip')}


def main():
    m=pd.read_csv(HERE/'manifest.csv')
    z=pd.read_csv(HERE/'coverage.csv')
    keys=set()
    for row in pd.read_csv(HERE/'inputs.csv').itertuples():
        file=ROOT/'results/replays/qlib'/row.ledger
        assert sha(file)==row.sha256
        x=pd.read_parquet(file,columns=['sym','enter','leave','late_loss'])
        x=x[x.late_loss.isna()]
        for k in ('enter','leave'):
            keys.update(zip(x.sym,x[k]))
    assert keys==set(zip(z.sym,z.tick)) and len(z)==len(keys)
    s3=HERE/'s3.json'
    if not s3.exists():
        with ThreadPoolExecutor(4) as pool:
            inv={k:v for h in pool.map(catalog,sorted(set(m.sym))) for k,v in h.items() if k in set(m.key)}
        s3.write_text(json.dumps(inv,sort_keys=True,indent=2),encoding='utf-8')
    inv=json.loads(s3.read_text())
    bytime={}
    for archive in m.itertuples():
        file=RAW/archive.key.split('/')[-1]
        data=file.read_bytes()
        assert sha256(data).hexdigest()==archive.sha256 and md5(data).hexdigest()==inv[archive.key]
        with zipfile.ZipFile(file) as ar:
            raw=ar.read(ar.namelist()[0]).decode('utf-8-sig')
        for item in csv.DictReader(io.StringIO(raw)):
            k=archive.sym,int(item['open_time'])
            assert k not in bytime
            bytime[k]=Decimal(item['quote_volume']),Decimal(item['volume'])
    errs=[]
    for r in z.itertuples():
        assert r.ok
        for step,vwap in [(0,r.base),(1,r.late)]:
            stamps=[MS+(r.tick*5+i+step)*MIN for i in range(5)]
            vals=[bytime[r.sym,k] for k in stamps]
            d=sum(q for q,v in vals)/sum(v for q,v in vals)
            errs.append(abs(float(d)/vwap-1))
    assert max(errs)<1e-11
    print(len(inv),'archive ETags verified and',len(errs),'VWAPs checked with Decimal. Largest relative difference',max(errs))
    files=['coverage.csv','manifest.csv','inputs.csv','checks.csv','summary.json','s3.json','supplement_minute.py','verify.py']
    (HERE/'files.sha256').write_text(''.join(f'{sha(HERE/f)} {f}\n' for f in files),encoding='utf-8',newline='\n')


if __name__=='__main__':
    main()
