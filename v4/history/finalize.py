"""Combine source-specific coverage counts without ever materializing a combined price table."""
from catalog import ROOT
from audit import sha
import pandas as pd
import json


def summarize():
    q=pd.read_csv(ROOT/'quality.csv')
    m=pd.read_csv(ROOT/'manifest.csv')
    a=pd.read_csv(ROOT/'api_checks.csv')
    d=pd.read_csv(ROOT/'daily_checks.csv')
    key=['sym','month']
    patch=d.groupby(key)[['matched','active','unavailable','restored_settlements']].sum().reset_index()
    total=q.merge(a,on=key,how='left',validate='1:1').merge(patch,on=key,how='left',validate='1:1')
    ordinals=total[['bar_rows','no_volume','funding_rows','funding_without_bar','matched','active',
                    'restored_settlements','unavailable','api_rows','timestamps_matched']].fillna(0).astype('int64')
    e=total[key].copy()
    e['monthly_bars']=ordinals.bar_rows
    e['new_daily_bars']=ordinals.matched
    e['total_bars']=e.monthly_bars+e.new_daily_bars
    e['active_bars']=ordinals.bar_rows-ordinals.no_volume+ordinals.active
    e['funding_archives']=ordinals.funding_rows
    e['funding_api']=ordinals.api_rows
    e['all_funding']=e.funding_archives+e.funding_api
    e['unresolved_internal_bars']=ordinals.unavailable
    e['unmatched_funding']=(ordinals.funding_without_bar+ordinals.funding_rows.where(total.no_bars,0)
                            +ordinals.api_rows-ordinals.timestamps_matched-ordinals.restored_settlements)
    assert e.unmatched_funding.ge(0).all() and e.unmatched_funding.le(e.all_funding).all()
    e['zero_only']=((e.total_bars>0)&(e.active_bars==0)).astype('int64')
    e['has_activity']=(e.active_bars>0).astype('int64')
    e['active_no_funding']=((e.active_bars>0)&(e.all_funding==0)).astype('int64')
    e.to_csv(ROOT/'effective_by_symbol.csv',index=False)
    by=e.drop(columns=['sym']).groupby('month').sum()
    by.to_csv(ROOT/'effective_by_month.csv')
    c={k:int(v) for k,v in by.sum().to_dict().items()}
    c.update(archives=len(m),archive_bytes=int(m.bytes.sum()),symbols=e.sym.nunique(),
             active_symbols=e.loc[e.has_activity==1,'sym'].nunique(),contract_months=len(e),
             daily_candidates=len(d),days_with_repairs=int(d.matched.gt(0).sum()),
             verified_overlap_bars=int(d.overlap.sum()))
    (ROOT/'effective.json').write_text(json.dumps(c,indent=2),encoding='utf-8')
    print(json.dumps(c,indent=2))
    includes=['files.sha256','daily_manifest.csv','daily_checks.csv','daily_by_month.csv','daily.py','watch_daily.py',
              'audit_daily.py','finalize.py','effective_by_symbol.csv','effective_by_month.csv','effective.json']
    includes+=['anomalies.py','anomalies.csv','anomaly_examples.csv']
    for folder in ['daily_index','anomaly_samples','absent','checksums']:
        includes+=sorted(f.relative_to(ROOT).as_posix() for f in (ROOT/folder).iterdir() if f.is_file())
    (ROOT/'supplement.sha256').write_text(''.join(f'{sha(ROOT/f)} {f}\n' for f in includes),encoding='utf-8',newline='\n')


if __name__=='__main__':
    summarize()
