"""Check each unavailable interior 5m timestamp against the public daily archive."""
import hashlib
import io
import pandas as pd
from fetch import ROOT, BASE, get, write

STEP = 300_000


def main():
    table = pd.read_csv(ROOT/'quality.csv')
    output = []
    (ROOT/'daily').mkdir(exist_ok=True)
    for r in table.loc[table.holes>0].itertuples():
        observed = pd.read_csv(ROOT/'5m'/f'{r.sym}-{r.month}.zip',usecols=[0]).open_time
        grid = set(range(observed.min(),observed.max()+1,STEP))
        missing = sorted(grid.difference(observed))
        assert len(missing)==r.holes
        by_day = {}
        for t in missing:
            by_day.setdefault(pd.Timestamp(t,unit='ms',tz='UTC').strftime('%Y-%m-%d'),set()).add(t)
        for day,ts in by_day.items():
            key = f'data/futures/um/daily/klines/{r.sym}/5m/{r.sym}-5m-{day}.zip'
            target = ROOT/'daily'/key.split('/')[-1]
            data = target.read_bytes() if target.exists() else get(BASE + key)
            if data and not target.exists():
                target.write_bytes(data)
            if data is None:
                output.append((r.sym,day,min(ts),max(ts),len(ts),0,0,'404',key))
            else:
                actual = set(pd.read_csv(io.BytesIO(data),compression='zip',usecols=[0]).iloc[:,0])
                output.append((r.sym,day,min(ts),max(ts),len(ts),len(actual),len(ts&actual),
                               hashlib.sha256(data).hexdigest(),key))
    write('gaps.csv','sym date first last missing daily_rows recoverable sha256 key',sorted(output))
    print('Interior gap-days',len(output),'missing bars',sum(r[4] for r in output),
          'also published in daily',sum(r[6] for r in output))


if __name__=='__main__':
    main()
