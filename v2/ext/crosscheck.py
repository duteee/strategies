"""Cross-check months with published funding but no monthly bar object against daily catalog."""
from concurrent.futures import ThreadPoolExecutor
import csv
from fetch import LIST,ROOT,get,ET,write


def count(c):
    sym,m = c
    prefix = f'data/futures/um/daily/klines/{sym}/5m/{sym}-5m-{m}-'
    root = ET.fromstring(get(LIST,{'prefix':prefix}))
    assert root.findtext('{*}IsTruncated')=='false'
    keys = [e.text for e in root.findall('{*}Contents/{*}Key') if e.text.endswith('.zip')]
    return sym,m,len(keys)


if __name__=='__main__':
    with (ROOT/'catalog.csv').open(encoding='utf-8') as fp:
        values=list(csv.reader(fp))[1:]
    unpaired = {(s,m) for s,m,*_ in values} - {(s,m) for s,m,f,*_ in values if f=='5m'}
    with ThreadPoolExecutor(4) as pool:
        rows = sorted(pool.map(count,unpaired))
    write('no_bars.csv','sym month daily_zips',rows)
    print('Funding months with daily archives and no monthly archive',[(s,m,n) for s,m,n in rows if n])
