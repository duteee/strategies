"""Reconcile catalog, downloaded batches and per-object checks. Produce monthly summaries."""
import hashlib
import json
import pandas as pd
from fetch import ROOT,MONTHS

KEY = ['sym','month','field']


def audit():
    catalog = pd.read_csv(ROOT/'catalog.csv', dtype={'etag':str})
    manifest = pd.read_csv(ROOT/'manifest.csv', dtype={'sha256':str})
    universe = pd.read_csv(ROOT/'universe.csv')
    quality = pd.read_csv(ROOT/'quality.csv')
    no_bars = pd.read_csv(ROOT/'no_bars.csv')
    assert tuple(sorted(universe.month.unique()))==MONTHS
    merged = catalog.merge(manifest,on=KEY,how='outer',indicator=True,validate='1:1')
    assert merged._merge.eq('both').all() and merged.status.eq('ok').all()
    assert merged['size'].eq(merged.bytes).all()
    assert merged.sha256.str.fullmatch('[0-9a-f]{64}').all()
    assert merged.etag.str.fullmatch('[0-9a-f]{32}').all()
    assert not universe.duplicated(KEY[:2]).any() and not quality.duplicated(KEY[:2]).any()
    assert set(zip(universe.sym,universe.month))==set(zip(quality.sym,quality.month))
    assert set(zip(no_bars.sym,no_bars.month))==set(zip(quality.sym[quality.no_bars],quality.month[quality.no_bars]))
    quality['all_zero_month']=quality.no_volume.eq(quality.bar_rows)
    quality['funding_only']=quality.no_bars * quality.funding_rows
    quality['live_bar_rows']=quality.bar_rows-quality.no_volume
    quality['with_bars']=~quality.no_bars
    rows = []
    for month,group in quality.groupby('month'):
        values = group[['no_bars','with_bars','no_funding','bar_rows','funding_rows','no_volume','live_bar_rows',
                        'all_zero_month','holes','funding_without_bar','funding_only','unusual_interval']].sum()
        rows.append(dict(month=month,universe=len(group),**{k:int(v) for k,v in values.items()}))
    summary = pd.DataFrame(rows)
    summary.to_csv(ROOT/'by_month.csv',index=False)
    print(summary.to_string(index=False))
    print('Totals',summary.iloc[:,1:].sum().to_dict())
    # Report inactive months and calendar breaks. A later relisting never fills a prior gap.
    zeros = quality.loc[quality.all_zero_month,['sym','month','bar_rows','funding_rows']]
    zeros.to_csv(ROOT/'inactive.csv',index=False)
    bars = quality.loc[quality.with_bars,['sym','month','bar_first','bar_last']].sort_values(['sym','month']).copy()
    bars['previous_last'] = bars.groupby('sym').bar_last.shift()
    bars['gap_bars'] = (bars.bar_first-bars.previous_last)/300_000-1
    assert not bars.gap_bars.lt(0).any()
    gaps = bars.loc[bars.gap_bars.gt(0),['sym','month','previous_last','bar_first','gap_bars']].convert_dtypes()
    gaps.to_csv(ROOT/'calendar_breaks.csv',index=False)
    print('Cross-month calendar breaks',len(gaps))
    print('5m archive symbols with any positive-volume bar',quality.loc[quality.live_bar_rows.gt(0),'sym'].nunique())
    print('No 5m monthly but at least one daily file',no_bars.daily_zips.gt(0).sum())
    coverage = json.loads((ROOT/'coverage.json').read_text())
    for item,digest in coverage.items():
        if item.startswith('sha256_'):
            assert hashlib.sha256((ROOT/item[7:]).read_bytes()).hexdigest()==digest
    integrity = ['duplicates','unsorted','off_grid','bad_bar','duplicate_funding_hour','unsorted_funding',
                 'invalid_funding','after_5m']
    assert quality[integrity].sum().sum()==0, 'Review integrity anomalies in quality.csv'
    files = ['universe.csv','catalog.csv','manifest.csv','quality.csv','no_bars.csv','by_month.csv','coverage.json','later.csv','inactive.csv','calendar_breaks.csv']
    if (ROOT/'gaps.csv').exists():
        gaps_daily = pd.read_csv(ROOT/'gaps.csv')
        if gaps_daily.missing.sum()==quality.holes.sum():
            for row in gaps_daily.itertuples():
                if row.sha256!='404':
                    archive = ROOT/'daily'/row.key.split('/')[-1]
                    assert hashlib.sha256(archive.read_bytes()).hexdigest()==row.sha256
            files.append('gaps.csv')
    (ROOT/'files.sha256').write_text(''.join(f'{hashlib.sha256((ROOT/f).read_bytes()).hexdigest()} {f}\n'
                                             for f in files), encoding='utf-8',newline='\n')


if __name__=='__main__':
    audit()
