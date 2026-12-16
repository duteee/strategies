"""Offline source custody checks. Never modifies any workspace outside minute/."""
import argparse
import csv
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

from sample import ROOT, HOME, RAW, EVENTS, DAYS

FILES=ROOT/'files.sha256'
ASSETS=(
    'README.md','mapping.csv','requests.csv','manifest.csv','archive_quality.csv','coverage.csv',
    'incomplete.csv','december.csv','crosscheck.csv','disagreements.csv','features.parquet',
    'vendor.csv','summary.json','verification.json','monthly_retained.csv','monthly_requests.csv',
    'monthly_manifest.csv',
)


def records(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def resolve(relative):
    p=(ROOT/relative).resolve()
    if not p.is_relative_to(HOME): raise ValueError(relative)
    return p


def inventory():
    """Cover completed snapshots retained when the full monthly plan was stopped."""
    used={(r['sym'],r['period']) for r in records('requests.csv')}
    old={(r['sym'],r['period']):r for r in records('monthly_manifest.csv')}
    with (ROOT/'monthly_retained.csv').open('w',encoding='utf8',newline='') as f:
        out=csv.writer(f)
        out.writerow(['sym','period','used','url','file','bytes','sha256','crc32','etag'])
        for p in sorted(RAW.glob('*-????-??.zip')):
            sym,period=p.stem[:-8],p.stem[-7:]
            if not re.fullmatch(r'\d{4}-\d{2}',period): raise ValueError(p)
            prior=old.get((sym,period))
            sha=digest(p)
            if prior and sha!=prior['sha256']: raise ValueError(p)
            name=f'{sym}-1m-{period}'
            url=f'https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1m/{name}.zip'
            with zipfile.ZipFile(p) as zipf:
                if zipf.namelist()!=[name+'.csv'] or zipf.testzip() is not None: raise ValueError(p)
                crc=hex(zipf.infolist()[0].CRC)
            out.writerow([sym,period,int((sym,period) in used),url,'raw/'+p.name,p.stat().st_size,
                          sha,crc,prior['etag'] if prior else ''])


def check():
    checked=set()
    for file in ['archive_quality.csv','monthly_retained.csv']:
        for r in records(file):
            if r.get('status')=='missing': continue
            p=resolve(r['file'])
            if p.stat().st_size!=int(r['bytes']) or digest(p)!=r['sha256']: raise ValueError(p)
            checked.add(p)
    required={(r['sym'],r['date']) for r in records('december.csv') if int(r['patched'])}
    for r in records('../dec/manifest.csv'):
        key=r['sym'],r['day']
        if key in required:
            if digest(resolve('../'+r['file']))!=r['sha256']: raise ValueError(key)
            required.remove(key)
    if required: raise ValueError(required)
    verification=json.loads((ROOT/'verification.json').read_text(encoding='utf8'))
    if digest(ROOT/'features.parquet')!=verification['features_sha256']: raise ValueError('Unverified table')
    print('verified raw minute archives',len(checked))


def snapshot():
    files=[ROOT/p for p in ASSETS]+list(ROOT.glob('*.py'))+[EVENTS,DAYS,ROOT.parent/'dec'/'manifest.csv']
    lines=[]
    for p in files:
        name=Path(os.path.relpath(p,ROOT)).as_posix()
        lines.append(digest(p)+'  '+name+'\n')
    return ''.join(sorted(lines,key=lambda row:row[66:]))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--inventory',action='store_true')
    args.add_argument('--create',action='store_true')
    opt=args.parse_args()
    if opt.inventory:
        inventory()
    else:
        check()
        if opt.create:
            with FILES.open('x',encoding='utf8',newline='\n') as f: f.write(snapshot())
        if FILES.read_text(encoding='utf8')!=snapshot():
            raise ValueError('Changed artifacts')
        print('verified checksum list',digest(FILES))
