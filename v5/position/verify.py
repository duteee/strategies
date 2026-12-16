"""Independent CSV/UTC verifier of sample membership, exact endpoints and all feature values."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256,md5
from pathlib import Path
from math import log, nan, isfinite
from time import perf_counter
from xml.etree import ElementTree as ET
import csv
import io
import json
import zipfile

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq

import official

BASE = datetime(2024,7,1,tzinfo=timezone.utc)
OUT = Path(__file__).resolve().parent
V3 = OUT.parents[1]/'v3'/'interest'
DIRECTORIES = {'v3':V3/'raw', 'v3_4h':V3/'raw4h', 'v5':OUT/'raw'}
RAW_NAMES = ['oi','value','top_acc','top_pos','all_acc','taker']


def fingerprint(p):
    return sha256(p.read_bytes()).hexdigest()


def load_csv(name,keys=('sym','date')):
    records = {}
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            k = tuple(row[t] for t in keys)
            assert k not in records, (name,k)
            records[k] = row
    return records


def sample():
    signals = pq.read_table(OUT.parent/'events.parquet',columns=['sym','t','stage']).to_pandas()
    keep = []
    dates = {}
    for i,(s,t) in enumerate(signals[['sym','t']].itertuples(index=False,name=None)):
        day = (BASE + timedelta(minutes=int(t)*5)).date().isoformat()
        if (s,day) not in dates:
            h = int.from_bytes(sha256((s+day).encode()).digest(),'big')
            dates[s,day] = s=='FIGHTUSDT' or h%10==0
        if dates[s,day]:
            keep.append(i)
    listed = load_csv('../days.csv')
    assert dates == {k:r['sample']=='True' for k,r in listed.items()}
    x = signals.iloc[keep].reset_index(drop=True)
    assert not x.duplicated(['sym','t']).any()
    return x


def requested(x):
    uses = defaultdict(lambda: defaultdict(list))
    for i,(s,t) in enumerate(x[['sym','t']].itertuples(index=False,name=None)):
        decision = BASE + timedelta(minutes=5*(int(t)+1))
        for j,lag in enumerate((10,15,25,70)):
            ref = decision-timedelta(minutes=lag)
            day = ref.date().isoformat()
            clock = ref.strftime('%Y-%m-%d %H:%M:%S')
            uses[s,day][clock].append((i,j))
    return uses


def check_earliest(archive):
    earliest = {}
    for (s,),r in load_csv('first.csv',('sym',)).items():
        proof = OUT/'first'/(s+'.xml')
        assert fingerprint(proof)==r['sha256']
        tree = ET.parse(proof).getroot()
        prefix = f'data/futures/um/daily/metrics/{s}/'
        assert tree.findtext('{*}Prefix') in (prefix,prefix+s+'-metrics-20')
        listed = [element.text for element in tree.findall('{*}Contents/{*}Key')]
        if listed:
            assert listed[0]==prefix+s+'-metrics-'+r['first_date']+'.zip'
        else:
            assert r['first_date']=='' and tree.findtext('{*}IsTruncated')=='false'
        earliest[s] = r['first_date']
    for (s,d),r in archive.items():
        if r['status']=='before_archive':
            assert d < earliest[s]
        if r['status']=='empty_directory':
            assert earliest[s]==''
    return len(earliest)


def raw_number(s):
    if s in ('','NaN','nan','null','NULL','None','N/A','na','-'):
        return nan
    x = float(s)
    return x if isfinite(x) and x>=0 else nan


def read_blocks(x,manifest,quality):
    """Parse every raw source, identify only exact clocks by string, and retain requested rows."""
    ref = requested(x)
    assert set(ref)==set(manifest)==set(quality)
    samples = [[None]*4 for _ in range(len(x))]
    total = Counter()
    for num,((s,d),r) in enumerate(manifest.items(),1):
        info = quality[s,d]
        assert info['source']==r['source'] and info['status']==r['status']
        if r['status']!='ok':
            assert r['status'] in ('before_archive','empty_directory','404')
            assert not r['sha256'] and int(info['observed'])==0
            continue
        f = DIRECTORIES[r['source']]/s/f'{s}-metrics-{d}.zip'
        b = f.read_bytes()
        assert len(b)==int(r['bytes']) and sha256(b).hexdigest()==r['sha256']
        if r['source']=='v5':
            assert md5(b).hexdigest()==r['etag']
        wanted = ref[s,d]
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            name, = z.namelist()
            assert name==f.stem+'.csv'
            text = z.read(name).decode('utf-8-sig')
        body = csv.reader(io.StringIO(text))
        header = next(body)
        assert header == ['create_time','symbol','sum_open_interest','sum_open_interest_value',
            'count_toptrader_long_short_ratio','sum_toptrader_long_short_ratio',
            'count_long_short_ratio','sum_taker_long_short_vol_ratio']
        found,conflicting = {},set()
        count = 0
        for row in body:
            if not row:
                continue
            count += 1
            clock = row[0]
            if '.' in clock:
                head,fraction = clock.split('.',1)
                if fraction and set(fraction)=={'0'}:
                    clock=head
            if row[1]!=s or clock not in wanted:
                continue
            nums = tuple(map(raw_number,row[2:]))
            if clock in found and not np.array_equal(found[clock],nums,equal_nan=True):
                conflicting.add(clock)
            found[clock] = nums
        assert count==int(info['rows'])
        matched=0
        for clock,locations in wanted.items():
            if clock not in found or clock in conflicting:
                continue
            ms = int(datetime.fromisoformat(clock).replace(tzinfo=timezone.utc).timestamp())*1000
            for i,j in locations:
                assert samples[i][j] is None
                samples[i][j] = (ms,found[clock])
                matched += 1
        assert matched==int(info['matched']), (s,d,matched,info['matched'])
        total['records_read'] += count
        total['exact_endpoints'] += matched
        total['archives_read'] += 1
        if num % 3000 == 0:
            print(num,'target days rechecked',flush=True)
    return samples,total


def ratio(a,b):
    return a/b if a>0 and b>0 else nan


def delta(a,b):
    return (a-b)/b if a>0 and b>0 else nan


def as_log(x):
    return log(x) if x>0 else nan


def point(item):
    d = dict.fromkeys(RAW_NAMES,nan) if item is None else dict(zip(RAW_NAMES,item[1],strict=True))
    d['px'] = ratio(d['value'],d['oi'])
    d['gap_pos_acc'] = as_log(d['top_pos'])-as_log(d['top_acc'])
    d['gap_pos_all'] = as_log(d['top_pos'])-as_log(d['all_acc'])
    d['gap_acc_all'] = as_log(d['top_acc'])-as_log(d['all_acc'])
    return d


def expected(sample):
    now, *prior = [point(item) for item in sample]
    row = {'o_'+k:v for k,v in now.items()}
    row['o_ok'] = now['oi']>0 and prior[1]['oi']>0
    for period,prev in zip((5,15,60),prior,strict=True):
        for k in now:
            if k=='taker':
                continue
            row['o_'+k+str(period)] = now[k]-prev[k] if k.startswith('gap_') else delta(now[k],prev[k])
        charge = row[f'o_oi{period}']
        px_delta = row[f'o_px{period}']
        build = cover = nan
        if isfinite(charge) and isfinite(px_delta):
            build = float(charge) if px_delta>0 and charge>0 else 0.
            cover = float(-charge) if px_delta>0 and charge<0 else 0.
        row[f'o_cover{period}'] = cover
        row[f'o_build{period}'] = build
    return row


def compare(x,samples,actual):
    pd.testing.assert_frame_equal(actual[['sym','t']],x[['sym','t']],check_exact=True)
    assert actual.o_ok.dtype==bool and str(actual.o_asof.dtype)=='Int64'
    predicted = pd.DataFrame.from_records(expected(sample) for sample in samples)
    assert set(actual)==set(predicted)|{'sym','t','o_asof'}
    times = np.array([sample[0][0] if sample[0] else -1 for sample in samples])
    np.testing.assert_equal(actual.o_asof.fillna(-1).to_numpy(dtype=np.int64),times)
    active = times>0
    target_ms = 1719792000000+(x.t.to_numpy()+1)*300000
    assert (target_ms[active]-times[active]==600000).all()
    for col in predicted:
        if col in ['o_ok',*['o_'+s for s in RAW_NAMES]]:
            np.testing.assert_equal(predicted[col].to_numpy(),actual[col].to_numpy(),err_msg=col)
        else:
            np.testing.assert_allclose(predicted[col].to_numpy(),actual[col].to_numpy(),
                                       rtol=5e-12,atol=5e-13,equal_nan=True,err_msg=col)
    return {'features_checked':len(predicted.columns)+1,'usable':int(actual.o_ok.sum()),
            'case_events':int(actual.sym.eq('FIGHTUSDT').sum()),'observed':int(active.sum())}


def legacy_test(result):
    """Only read public metric columns from V3. Require exact snapshots for all shared keys."""
    metrics = {'oi':'o_oi','oi_value':'o_value','top_acc':'o_top_acc','top_pos':'o_top_pos',
               'all_acc':'o_all_acc','taker_ratio':'o_taker'}
    cols = ['sym','t','oi_tick','oi_15m','oi_1h',*metrics]
    wanted = ['sym','t','o_oi15','o_oi60','o_asof',*metrics.values()]
    common = []
    for batch in pq.ParquetFile(V3/'aligned.parquet').iter_batches(columns=cols,batch_size=65536,use_threads=False):
        selected = result[wanted].merge(batch.to_pandas(),on=['sym','t'],how='inner',validate='one_to_one')
        if len(selected):
            common.append(selected)
    joined = pd.concat(common,ignore_index=True)
    assert not joined.duplicated(['sym','t']).any() and len(joined)>0
    for old,new in metrics.items():
        np.testing.assert_equal(joined[old].to_numpy(),joined[new].to_numpy(),err_msg=old)
    ticks = (joined.oi_tick*300000+1719792000000).fillna(-1).to_numpy(dtype=np.int64)
    np.testing.assert_equal(ticks,joined.o_asof.fillna(-1).to_numpy(dtype=np.int64))
    for old,new in [('oi_15m','o_oi15'),('oi_1h','o_oi60')]:
        ok = joined.oi>0
        np.testing.assert_allclose(joined.loc[ok,old],joined.loc[ok,new],rtol=1e-12,atol=1e-13,equal_nan=True)
    return len(joined)


def verify():
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    start = perf_counter()
    x = sample()
    scope = json.loads((OUT/'scope.json').read_bytes())
    assert len(x)==scope['rows']
    assert fingerprint(OUT.parent/'events.parquet')==scope['events_sha256']
    assert fingerprint(OUT.parent/'days.csv')==scope['days_sha256']
    manifest = load_csv('manifest.csv')
    quality = load_csv('quality.csv')
    assert len(manifest)==scope['jobs']
    first = check_earliest(manifest)
    checksums = official.checks(offline=True)
    actual = pd.read_parquet(OUT/'features.parquet')
    points, counts = read_blocks(x,manifest,quality)
    summary = compare(x,points,actual)
    overlap = legacy_test(actual)
    resources = ['scope.json','jobs.csv','first.csv','manifest.csv','official.csv','quality.csv',
                 'coverage_stage.csv','coverage_year.csv','coverage_month.csv','coverage_case.csv',
                 'features.parquet','missing_endpoints.csv','source.py','align.py','test_position.py',
                 'official.py','verify.py']
    hashes = {name:fingerprint(OUT/name) for name in resources}
    info = json.loads((OUT/'summary.json').read_bytes())
    assert info['features_sha256']==hashes['features.parquet']
    assert summary['usable']==info['usable'] and counts['exact_endpoints']==info['audit']['matched']
    m = psutil.Process().memory_info()
    result = dict(status='passed',rows=len(actual),legacy_matches=overlap,days=len(manifest),
                  first_archive_proofs=first,official_proofs=checksums,**counts,**summary,
                  peak_rss_bytes=int(getattr(m,'peak_wset',m.rss)),elapsed_seconds=round(perf_counter()-start,2))
    print(json.dumps(result),flush=True)
    result['sha256'] = hashes
    tmp=OUT/'verification.json.part'
    tmp.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    tmp.replace(OUT/'verification.json')


if __name__=='__main__':
    verify()
