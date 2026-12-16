"""Check S3 daily-object inventory for missing 5m monthly archives. No synthetic prices."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from xml.etree import ElementTree as ET
import csv
from catalog import ROOT,fetch,write


def lookup(pair):
    s,m=pair
    place=ROOT/'absent'/f'{s}-{m}.xml'
    key=f'data/futures/um/daily/klines/{s}/5m/{s}-5m-{m}-'
    if not place.exists():
        payload=fetch.get(fetch.LIST,{'prefix':key})
        place.write_bytes(payload)
    b=place.read_bytes()
    tree=ET.fromstring(b)
    assert tree.findtext('{*}IsTruncated')=='false'
    keys=[n.text for n in tree.findall('{*}Contents/{*}Key') if n.text.endswith('.zip')]
    assert all(k.startswith(key) for k in keys)
    return s,m,len(keys),sha256(b).hexdigest()


def main():
    (ROOT/'absent').mkdir(exist_ok=True)
    with (ROOT/'catalog.csv').open(encoding='utf-8') as f:
        x=list(csv.DictReader(f))
    absent=sorted({(r['sym'],r['month']) for r in x}-{(r['sym'],r['month']) for r in x if r['field']=='5m'})
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(lookup,absent))
    write('no_bars.csv','sym month daily_zips response_sha256',rows)
    print(len(rows),'months without 5m archives',sum(r[2] for r in rows),'corresponding daily zips')


if __name__=='__main__':
    main()
