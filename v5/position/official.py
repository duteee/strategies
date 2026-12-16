"""Deterministic monthly and case checksums. Check every CDN 404 against the public S3 listing."""
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as ET
import csv
import json

from source import ROOT, V3, CASE, LIST, CDN, PFX, digest, request, save, save_csv

PROOFS = ROOT/'proofs'


def selection(rows):
    keys = set()
    covered_month = set()
    for r in rows:
        if r['status']=='404':
            keys.add((r['sym'],r['date'],'404'))
        if r['status']!='ok':
            continue
        month = r['date'][:7]
        if month not in covered_month or r['sym']==CASE:
            covered_month.add(month)
            keys.add((r['sym'],r['date'],'sha256'))
    return sorted(keys,key=lambda k:(k[1],k[0]))


def prove(key,h,offline):
    s,d,kind = key
    name = f'{s}-metrics-{d}.zip'
    object_name = PFX+s+'/'+name
    suffix = '.CHECKSUM' if kind=='sha256' else '.xml'
    cache = PROOFS/(name+suffix)
    legacy = V3/'checksums'/(name+suffix)
    if cache.exists():
        b = cache.read_bytes()
    elif legacy.exists() and kind=='sha256':
        b = legacy.read_bytes()
    elif offline:
        raise FileNotFoundError(cache)
    elif kind=='sha256':
        b = request(CDN+object_name+'.CHECKSUM').content
    else:
        b = request(LIST,{'prefix':object_name,'max-keys':'2'}).content
    if kind=='sha256':
        expected,filename = b.decode('utf-8-sig').strip().split()
        assert filename.lstrip('*')==name and expected==h
    else:
        doc = ET.fromstring(b)
        assert doc.findtext('{*}Prefix')==object_name
        assert doc.findtext('{*}IsTruncated')=='false'
        listed = [r.findtext('{*}Key') for r in doc.findall('{*}Contents')]
        assert object_name not in listed, (s,d,'unexpected published object')
    if not cache.exists() and not offline:
        save(cache,b)
    return s,d,kind,h,digest(b)


def checks(offline=True):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    with (ROOT/'manifest.csv').open(encoding='utf-8',newline='') as f:
        rows = list(csv.DictReader(f))
    scope = json.loads((ROOT/'scope.json').read_bytes())
    assert len(rows)==scope['jobs'] and not any(r['status']=='error' for r in rows)
    hashes = {(r['sym'],r['date']):r['sha256'] for r in rows}
    goals = selection(rows)
    print('Proofs',len(goals),'offline',offline,flush=True)
    if not offline:
        PROOFS.mkdir(exist_ok=True)
    def check(k):
        return prove(k,hashes[k[:2]],offline)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(check,goals))
    if not offline:
        save_csv('official.csv','sym date proof zip_sha256 proof_sha256',records)
    else:
        with (ROOT/'official.csv').open(encoding='utf-8',newline='') as f:
            assert list(csv.reader(f))[1:]==[list(r) for r in records]
    print('Checksums',sum(r[2]=='sha256' for r in records),
          'Unlisted objects',sum(r[2]=='404' for r in records),flush=True)
    return len(records)


if __name__=='__main__':
    checks(offline=False)
