"""Check a predetermined public SHA-256 document for each month and archive type."""
import argparse
from hashlib import sha256
import csv
import time
from catalog import ROOT,MONTHS,write,fetch
from download import filepath


def verify(wait):
    with (ROOT/'catalog.csv').open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    sample=[next(r for r in rows if r['field']==k and r['month']==m) for m in MONTHS for k in ['5m','fundingRate']]
    proof=ROOT/'checksums'
    proof.mkdir(exist_ok=True)
    saved=[]
    for rec in sample:
        s,m,k=rec['sym'],rec['month'],rec['field']
        archive=filepath(s,m,k)
        target=proof/(rec['key'].split('/')[-1]+'.CHECKSUM')
        until=time.monotonic()+300
        while not archive.exists() and wait and time.monotonic()<until:
            time.sleep(2)
        if not target.exists():
            time.sleep(1)
            raw=fetch.get(fetch.BASE+rec['key']+'.CHECKSUM')
            assert raw is not None
            target.write_bytes(raw)
        h,name=target.read_text(encoding='ascii').strip().split()
        assert name.lstrip('*')==rec['key'].split('/')[-1]
        assert sha256(archive.read_bytes()).hexdigest()==h
        saved.append((s,m,k,h,rec['key']+'.CHECKSUM'))
        write('official.csv','sym month field sha256 proof_path',saved)
        if k=='fundingRate':
            print(m,len(saved),'official checks passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--wait',action='store_true')
    verify(p.parse_args().wait)
