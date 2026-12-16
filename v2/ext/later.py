"""Auxiliary inventory only. Do not download any later-period archives."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from fetch import dirs,objects,write
from exclusions import EXCLUDE

LATER = tuple(f'{2025+(i-1)//12}-{(i-1)%12+1:02d}' for i in range(7,24))


def main():
    prefixes = sorted({'fundingRate/'+s[0] for s in dirs('fundingRate/')})
    with ThreadPoolExecutor(5) as pool:
        results = pool.map(partial(objects,months=LATER),prefixes)
        fund = sorted({(r[0],r[1]) for batch in results for r in batch if r[0] not in EXCLUDE})
    write('later.csv','sym month',fund)
    print('later',len(fund),len({s for s,m in fund}),min(m for s,m in fund),max(m for s,m in fund))


if __name__=='__main__':
    main()
