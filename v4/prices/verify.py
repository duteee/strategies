"""Independently audit all 11 fields against archived bytes. Does not call build.py."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter
import argparse
import calendar
import csv
import io
import json
import platform
import runpy
import zipfile

import numpy as np
import psutil

OUT = Path(__file__).resolve().parent
RAW = OUT.parent / 'history'
EXCLUSION_FILE = OUT.parents[1] / 'v2' / 'ext' / 'exclusions.py'
START = date(2021, 1, 1)
LENGTH = (date(2024, 7, 1) - START).days * 288
MONTHS = [f'{y}-{m:02}' for y in range(2021, 2025)
          for m in range(1, 13) if (y, m) < (2024, 7)]
T0 = 1609459200000
DELTA = 300000


def checksum(path):
    with path.open('rb') as fh:
        return file_digest(fh, 'sha256').hexdigest()


def records(path, *keys):
    out = {}
    with path.open(encoding='utf-8-sig', newline='') as fh:
        for d in csv.DictReader(fh):
            k = tuple(d[x] for x in keys)
            if len(k) == 1:
                k = k[0]
            assert k not in out, (path, 'duplicate key', k)
            out[k] = d
    return out


def inventory():
    """Check that the input ledger is exactly the eligible catalog plus the API gaps."""
    catalog = records(RAW/'catalog.csv', 'sym', 'month', 'field')
    manifest = records(RAW/'manifest.csv', 'sym', 'month', 'field')
    api = records(RAW/'api_manifest.csv', 'sym', 'month')
    ledger = records(OUT/'inputs.csv', 'sym', 'period', 'source')
    assert catalog.keys() == manifest.keys()
    assert sorted({k[1] for k in catalog}) == MONTHS
    assert set(api) == {(s, m) for s, m, f in catalog
                        if f == '5m' and (s, m, 'fundingRate') not in catalog}
    excluded = {k[0] for k in catalog} & runpy.run_path(str(EXCLUSION_FILE))['EXCLUDE']
    sources = defaultdict(dict)
    expected = {}
    for key, row in manifest.items():
        s, m, f = key
        assert row['status'] == 'ok' and row['bytes'] == catalog[key]['size']
        if s not in excluded:
            expected[key] = row['sha256']
            sources[s][m, f] = row
    for (s, m), row in api.items():
        if s not in excluded:
            assert row['status'] in ('ok', 'empty', 'invalid_symbol')
            assert (int(row['rows']) > 0) == (row['status'] == 'ok')
            expected[s, m, 'api'] = row['sha256']
            sources[s][m, 'api'] = row
    for (s, d), row in records(RAW/'daily_manifest.csv', 'sym', 'date').items():
        if s not in excluded:
            assert (s, d[:7], '5m') in catalog and d[:7] == row['month']
            assert row['status'] in ('ok', '404')
            if row['status'] == 'ok':
                expected[s, d, 'daily'] = row['sha256']
            sources[s][d, 'daily'] = row
    assert expected == {k: v['sha256'] for k, v in ledger.items()}
    return excluded, sources


def archive(sym, month, field, info):
    """Alternative NumPy text decoder. Actual 2021–24 raw millisecond integers fit float64."""
    if field == 'daily':
        p = RAW/'daily'/f'{sym}-{month}.zip'
        field = '5m'
    else:
        p = RAW/'raw'/field/f'{sym}-{month}.zip'
    buf = p.read_bytes()
    assert sha256(buf).hexdigest() == info['sha256'] and len(buf) == int(info['bytes'])
    with zipfile.ZipFile(io.BytesIO(buf)) as zf:
        member, = zf.namelist()
        assert member == f'{sym}-{field}-{month}.csv'
        csv_bytes = zf.read(member)
    lines = io.BytesIO(csv_bytes)
    head = lines.readline().decode('utf-8-sig').strip().split(',')
    header = 0 if head[0].isdecimal() else 1
    assert header == int(info['header'])
    lines.seek(0)
    data = np.loadtxt(lines, delimiter=',', skiprows=header, ndmin=2, comments=None)
    assert data.shape[1] == (12 if field == '5m' else 3)
    assert data.shape[0] > 0 and np.isfinite(data).all()
    assert np.array_equal(data[:, 0], data[:, 0].astype(np.int64))
    return data


def read_api(sym, month, info):
    p = RAW/'api'/'fundingRate'/f'{sym}-{month}.json'
    assert checksum(p) == info['sha256']
    entries = json.loads(p.read_text(encoding='utf-8'))
    assert len(entries) == int(info['rows'])
    assert all(z['symbol'] == sym for z in entries)
    return [(int(z['fundingTime']), float(z['fundingRate']), float(z.get('markPrice') or 0))
            for z in entries]


def recompute_month(sym, month, src, anomalies=None):
    y, m = map(int, month.split('-'))
    off = (date(y, m, 1) - START).days * 288
    stamp = T0 + DELTA * off
    bars = calendar.monthrange(y, m)[1] * 288
    exp = np.full((bars, 11), np.nan, dtype=np.float32)
    has_k = (month, '5m') in src
    has_f = (month, 'fundingRate') in src
    has_api = (month, 'api') in src
    assert not (has_f and has_api)
    requests = archives = overlaps = added = unresolved = 0
    holes = bad_vw = n = 0
    if has_k:
        data = archive(sym, month, '5m', src[month, '5m'])
        for (d, field), info in src.items():
            if field != 'daily' or d[:7] != month:
                continue
            requests += 1
            unresolved += int(info['missing_requested'])
            if info['status'] == '404':
                assert int(info['matched']) == 0
                continue
            archives += 1
            daily = archive(sym, d, 'daily', info)
            assert len(daily) == int(info['rows'])
            utc_day = T0 + (date.fromisoformat(d) - START).days * 86400000
            assert ((daily[:, 0] >= utc_day) & (daily[:, 0] < utc_day + 86400000)).all()
            shared, ix, jj = np.intersect1d(data[:, 0], daily[:, 0], return_indices=True)
            assert np.array_equal(data[ix, :11], daily[jj, :11])
            fresh = np.setdiff1d(np.arange(len(daily)), jj)
            assert len(fresh) == int(info['matched'])
            overlaps += len(shared)
            added += len(fresh)
            unresolved -= len(fresh)
            data = np.vstack([data, daily[fresh]])
            data = data[np.argsort(data[:, 0])]
        t = data[:, 0].astype(np.int64)
        grid, remainder = np.divmod(t - stamp, DELTA)
        assert not remainder.any() and np.all(np.diff(grid) > 0)
        assert 0 <= grid[0] <= grid[-1] < bars
        assert np.array_equal(data[:, 6], t + 299999)
        assert np.all(data[:, 8] == data[:, 8].astype(np.float32))
        n = len(grid)
        holes = int(grid[-1] - grid[0] + 1 - n)
        for dst, source in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 7), (9, 10), (10, 8)):
            exp[grid, dst] = data[:, source]
        ok = data[:, 5] != 0
        exp[grid[ok], 5] = data[ok, 7] / data[ok, 5]
        outside = (exp[:, 5] < 0.9999 * exp[:, 2]) | (exp[:, 5] > 1.0001 * exp[:, 1])
        bad_vw = int(outside.sum())
        if anomalies is not None:
            bad_base = data[:, 9] > data[:, 5]
            bad_quote = data[:, 10] > data[:, 7]
            missing_volume = (data[:, 5] == 0) & (data[:, 7] > 0)
            suspect = outside[grid] | bad_base | bad_quote | missing_volume
            for j in np.flatnonzero(suspect):
                i = int(grid[j])
                raw_vwap = data[j, 7] / data[j, 5] if data[j, 5] else ''
                anomalies.append((sym, off+i, utc(off+i), int(outside[i]), int(bad_base[j]), int(bad_quote[j]),
                                  int(missing_volume[j]), raw_vwap, *data[j,[3,2,5,7,9,10]], int(data[j, 8])))
        exp[outside, 5] = np.nan
        exp[outside, 9:] = np.nan
    events = []
    if has_f:
        events = [(int(ts), value, 0.0) for ts, _, value in
                  archive(sym, month, 'fundingRate', src[month, 'fundingRate'])]
    if has_api:
        events = read_api(sym, month, src[month, 'api'])
    by_bar = {}
    for ts, value, mark in events:
        j = (ts - stamp) // DELTA
        assert 0 <= j < bars and np.isfinite(value)
        if j in by_bar and by_bar[j][0] != 0.0:
            assert value == 0.0, (sym, month, 'multiple nonzero fees', j)
        else:
            by_bar[j] = value, mark
    marks = 0
    for j, (value, mark) in by_bar.items():
        exp[j, 7] = value
        exp[j, 8] = mark if mark > 0 else exp[j, 0]
        marks += int(mark > 0)
    count = int((exp[:, 4] > 0).sum())
    row = dict(has_price_archive=int(has_k), has_rate_archive=int(has_f), rows=n, liquid=count,
               zero_quote=n-count, bar_gaps=holes, funding_messages=len(events),
               funding_rates=len(by_bar), rates_without_mark=len(by_bar)-int(np.isfinite(exp[:, 8]).sum()),
               duplicates_collapsed=len(events)-len(by_bar), bad_vwap=bad_vw,
               api_messages=len(events) if has_api else 0, api_marks=marks,
               daily_requests=requests, daily_archives=archives, daily_overlaps=overlaps,
               daily_filled=added, daily_unresolved=unresolved)
    return off, exp, row


def match_record(actual, expected, keys):
    values = {k: actual[k] for k in actual if k not in keys}
    wanted = {k: str(v) for k, v in expected.items()}
    assert values == wanted, (actual, wanted)


def check_matrix(sym, month, data, expected):
    if not np.array_equal(data, expected, equal_nan=True):
        different = (data != expected) & ~(np.isnan(data) & np.isnan(expected))
        i, j = np.argwhere(different)[0]
        raise AssertionError((sym, month, i, j, data[i, j], expected[i, j],
                              'different per column', different.sum(axis=0).tolist()))


def utc(i):
    return datetime.fromtimestamp(1609459200 + 300 * i, tz=timezone.utc).strftime('%Y-%m-%dT%H:%MZ')


def audit_gaps(sym, panel):
    """Separate holes in the source timeline from zero-volume candles or gaps outside listing."""
    if panel is None:
        return [], []
    sent = np.flatnonzero(np.isfinite(panel[:, 0]))
    no_price = np.flatnonzero(np.isfinite(panel[:, 7]) & np.isnan(panel[:, 8]))
    holes = []
    for k in np.flatnonzero(np.diff(sent) > 1):
        first, stop = int(sent[k]) + 1, int(sent[k + 1])
        rates = int(np.isfinite(panel[first:stop, 7]).sum())
        holes.append((sym, first, stop, utc(first), utc(stop), stop - first, rates))
    assert sum(row[5] for row in holes) == sent[-1] - sent[0] + 1 - len(sent)
    unpriced = []
    for step in map(int, no_price):
        assert not np.isfinite(panel[step, 0])
        where = ('before_first_bar' if step < sent[0] else
                 'after_last_bar' if step > sent[-1] else 'internal_gap')
        unpriced.append((sym, step, utc(step), repr(float(panel[step, 7])), where))
    return holes, unpriced


def write_table(name, cols, records):
    target = OUT / name
    tmp = target.with_suffix('.csv.part')
    with tmp.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.writer(fh, lineterminator='\n')
        writer.writerow(cols.split())
        writer.writerows(records)
    tmp.replace(target)


def check_symbol(sym, src, monthly, details, quality, skipped):
    path = OUT / f'{sym}.npy'
    panel = None
    if sym in quality:
        panel = np.load(path, allow_pickle=False, mmap_mode='r')
        assert panel.shape == (LENGTH, 11) and panel.dtype == np.float32
    summary, annual = Counter(), defaultdict(Counter)
    bounds = {}
    anomalies = []
    for month in MONTHS:
        try:
            off, expected, rec = recompute_month(sym, month, src, anomalies)
            if panel is not None:
                check_matrix(sym, month, panel[off:off+len(expected)], expected)
            if rec['has_price_archive'] or rec['has_rate_archive']:
                match_record(monthly[sym, month], rec, ('sym', 'month'))
        except Exception as e:
            raise ValueError(f'Failed {sym} {month}: {e!r}') from e
        for name, valid in (('price', np.isfinite(expected[:, 0])), ('liquid', expected[:, 4] > 0)):
            locs = np.flatnonzero(valid)
            if len(locs):
                bounds.setdefault(name + '0', off + locs[0])
                bounds[name + '1'] = off + locs[-1]
        rec.update(bad_taker=int(np.count_nonzero(expected[:, 9] > expected[:, 4])),
                   zero_count_traded=int(np.count_nonzero((expected[:, 4] > 0) & (expected[:, 10] == 0))))
        summary.update(rec)
        annual[month[:4]].update(rec)
    detail = dict(supplied=summary['rows'], first_bar=bounds.get('price0', ''), last_bar=bounds.get('price1', ''),
                  zero_quote=summary['zero_quote'], rates_without_mark=summary['rates_without_mark'],
                  duplicates_collapsed=summary['duplicates_collapsed'], count_precision_loss=0,
                  bad_taker=summary['bad_taker'], zero_count_traded=summary['zero_count_traded'])
    match_record(details[sym], detail, ('sym',))
    if 'liquid0' in bounds:
        start, last = bounds['liquid0'], bounds['liquid1']
        row = dict(first=start, last=last, liquid=summary['liquid'], gaps=last-start+1-summary['liquid'],
                   rates=summary['funding_rates'], bad_vwap=summary['bad_vwap'], compared=0, mismatch=0,
                   qlib=0, public_fill=0, sha256=checksum(path))
        match_record(quality[sym], row, ('sym',))
    else:
        assert sym in skipped and sym not in quality
        assert skipped[sym]['reason'] == ('no_positive_quote' if summary['rows'] else 'no_kline_archive')
    return annual, *audit_gaps(sym, panel), anomalies


def peak():
    info = psutil.Process().memory_info()
    return int(getattr(info, 'peak_wset', info.rss))


def verify(workers=4):
    if not __debug__:
        raise RuntimeError('Assertions are required')
    start = perf_counter()
    excluded, sources = inventory()
    monthly = records(OUT/'monthly.csv', 'sym', 'month')
    quality = records(OUT/'quality.csv', 'sym')
    details = records(OUT/'details.csv', 'sym')
    skipped = records(OUT/'skipped.csv', 'sym')
    assert set(sources) == set(details)
    assert set(sources) | excluded == set(skipped) | set(quality)
    assert not (set(skipped) & set(quality))
    assert set(quality) == {p.stem for p in OUT.glob('*.npy')}
    assert excluded == {s for s, r in skipped.items() if r['reason'] == 'v2_exclusion'}
    assert {(s, m) for s, data in sources.items() for m, k in data if k != 'daily'} == set(monthly)
    years = defaultdict(Counter)
    missing, unpriced, anomalies = [], [], []
    print('Auditing', len(quality), 'panels and', len(monthly), 'contract months', flush=True)

    def audit(sym):
        return check_symbol(sym, sources[sym], monthly, details, quality, skipped)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (yearly, gaps, fees, suspect) in enumerate(pool.map(audit, sorted(sources)), 1):
            anomalies.extend(suspect)
            missing.extend(gaps)
            unpriced.extend(fees)
            for y, counters in yearly.items():
                years[y].update(counters)
                years[y]['symbols_with_positive_quote'] += int(counters['liquid'] > 0)
            if not i % 50 or i == len(sources):
                print(i, 'symbols', round(perf_counter()-start, 2), 's, peak', peak()/1e6, 'MB', flush=True)
                assert peak() < 10**9
    with (OUT/'annual.csv').open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, ['year', *years['2021'].keys()], lineterminator='\n')
        writer.writeheader()
        for y, counters in sorted(years.items()):
            writer.writerow(dict(year=y, **counters))
    write_table('anomalies.csv',
                'sym t utc bad_vwap bad_base_taker bad_quote_taker missing_volume '
                'raw_vwap low high volume quote_volume taker_buy_volume taker_buy_quote_volume count', anomalies)
    write_table('missing_bars.csv', 'sym first_t stop_t first_utc stop_utc bars funding_rates', missing)
    write_table('unpriced_funding.csv', 'sym t utc rate reason', unpriced)
    totals = Counter()
    for row in years.values():
        totals.update(row)
    del totals['symbols_with_positive_quote']
    artifacts = ['build.py', 'verify.py', 'test_prices.py', 'inputs.csv', 'quality.csv', 'monthly.csv',
                 'details.csv', 'skipped.csv', 'annual.csv', 'regression.csv', 'missing_bars.csv', 'unpriced_funding.csv', 'anomalies.csv']
    result = dict(status='passed', method='numpy.loadtxt, UTC calendar, exact float32 with NaN locations',
                  checks=['catalog', 'sha256_input', 'all_11_columns', 'sha256_output', 'monthly', 'details', 'quality'],
                  published=len(quality), steps=LENGTH, columns=11, checked_cells=LENGTH*11*len(quality),
                  excluded=sorted(excluded), skipped=sorted(set(skipped)-excluded),
                  input_files=sum(r['status'] != '404' for src in sources.values() for r in src.values()),
                  contract_months=len(monthly), totals=totals,
                  missing_internal_intervals=len(missing), missing_internal_bars=sum(row[5] for row in missing),
                  unpriced_reasons=Counter(row[4] for row in unpriced),
                  anomalous_bars=len(anomalies), bad_base_taker=sum(row[4] for row in anomalies),
                  bad_quote_taker=sum(row[5] for row in anomalies),
                  python=platform.python_version(), numpy=np.__version__, workers=workers,
                  source_hashes={p.name: checksum(p) for p in (EXCLUSION_FILE, RAW/'catalog.csv',
                                 RAW/'manifest.csv', RAW/'api_manifest.csv', RAW/'daily_manifest.csv')},
                  hashes={p: checksum(OUT/p) for p in artifacts}, peak_rss_bytes=peak(),
                  seconds=round(perf_counter()-start, 2))
    tmp = OUT/'verification.json.part'
    tmp.write_text(json.dumps(result, indent=2), encoding='utf-8')
    tmp.replace(OUT/'verification.json')
    print(json.dumps({k: v for k, v in result.items() if not k.endswith('hashes')}), flush=True)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, choices=[1, 2, 3, 4], default=4)
    verify(ap.parse_args().workers)
