"""Offline invariants, negative tests and direct monthly comparisons with the alternative decoder."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

import build as b
import verify as v


def matrix(n=12):
    return np.full((n, 11), np.nan, dtype=np.float32)


def kline(offset=0, quote='10.5', count=2, volume='1'):
    t = b.BASE + offset
    return f'{t},10,12,9,11,{volume},{t + 299999},{quote},{count},0.5,5,0\n'.encode()


def settlement(offset=0, rate=0.0002):
    return f'{b.BASE+offset},8,{rate}\n'.encode()


class Unit(unittest.TestCase):
    def test_calendar_bounds_and_leap_day(self):
        self.assertEqual(b.BASE, 1609459200000)
        self.assertEqual(b.SIZE, 367776)
        self.assertEqual(b.STOP, 1719792000000)
        self.assertEqual((b.ms('2024-03') - b.ms('2024-02')) // b.STEP, 288 * 29)
        self.assertEqual((b.ms('2023-03') - b.ms('2023-02')) // b.STEP, 288 * 28)
        self.assertEqual(b.following('2022-12'), '2023-01')

    def test_scales_and_mixed_input(self):
        for raw in (b.BASE // 1000, b.BASE, b.BASE * 1000 + 999, b.BASE * 10**6 + 999999):
            self.assertEqual(b.classify_timestamps([raw])[0], b.BASE)
        for raw in ([b.BASE, b.BASE * 1000], [42]):
            with self.assertRaises(ValueError):
                b.classify_timestamps(raw)

    def test_mixed_headers_and_field_positions(self):
        for head in [0, 1]:
            raw = ((','.join(b.KLINE)+'\n').encode() if head else b'') + kline()
            z = b.parse_csv(raw, '5m', str(head))
            a = matrix()
            b.place(a, '2021-01', '5m', z, b.BASE)
            b.finalize(a)
            np.testing.assert_equal(a[0], [10, 12, 9, 11, 10.5, 10.5, np.nan, np.nan, np.nan, 5, 2])
            self.assertTrue(np.isnan(a[1:]).all())
            with self.assertRaises(ValueError):
                b.parse_csv(raw, '5m', str(1 - head))
        malformed = ','.join(b.KLINE).replace('high,low', 'low,high')
        with self.assertRaises(ValueError):
            b.parse_csv(malformed.encode() + b'\n' + kline(), '5m')

    def test_kline_failure_cases(self):
        variants = [kline(1), kline()+kline(), kline(b.STEP)+kline(),
                    kline(b.STEP*12), kline(b.STEP*288*31),
                    kline().replace(b'9459499999', b'9459499998'),
                    kline(quote='-1'), kline(count=16777217),
                    kline().replace(b',12,9,', b',10,9,')]
        for raw in variants:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                b.place(matrix(), '2021-01', '5m', b.parse_csv(raw, '5m'), b.BASE)

    def test_zero_quote_and_bad_vwap(self):
        a = matrix()
        raw = kline(quote=0, count=0, volume=0).replace(b',0.5,5,', b',0,0,')
        raw += kline(offset=b.STEP*2, quote='13.5')
        b.place(a, '2021-01', '5m', b.parse_csv(raw, '5m'), b.BASE)
        active, _, bad = b.finalize(a)
        np.testing.assert_equal(active, [2])
        self.assertTrue(np.isnan(a[:, b.VW]).all())
        self.assertTrue(bad[2] and not bad[0] and not bad[1])
        self.assertTrue(np.isnan(a[1]).all())
        self.assertEqual(a[0,b.C], 11)
        np.testing.assert_equal(a[0,9:], [0, 0])
        np.testing.assert_equal(a[2,9:], [np.nan, np.nan])
        self.assertEqual(a[2,b.Q], 13.5)

    def test_funding_boundaries_and_duplicate_rule(self):
        a = matrix()
        b.place(a, '2021-01', '5m', b.parse_csv(kline(), '5m'), b.BASE)
        raw = settlement(0, 0) + settlement(299999) + settlement(300000, -0.0001)
        n = b.place(a, '2021-01', 'fundingRate', b.parse_csv(raw, 'fundingRate'), b.BASE)
        _, paid, _ = b.finalize(a)
        self.assertEqual(n, 1)
        np.testing.assert_equal(paid, [0, 1])
        np.testing.assert_equal(a[:2, b.RATE], np.array([0.0002,-0.0001], dtype='f'))
        self.assertEqual(a[0,b.MARK], 10)
        self.assertTrue(np.isnan(a[1,b.MARK]))
        self.assertTrue(np.isnan(a[2:,b.RATE]).all())
        self.assertTrue(np.isnan(a[:,b.LATE]).all())
        with self.assertRaises(ValueError):
            b.settle([0, 0], [0.0001, -0.0001])
        with self.assertRaises(ValueError):
            b.place(a, '2021-01', 'fundingRate', b.parse_csv(settlement(), 'fundingRate'), b.BASE)

    def test_api_bounds_hash_and_symbol(self):
        a = matrix()
        rec = dict(sym='XUSDT', month='2021-01', rows='1', status='ok')
        payload = b'[{"symbol":"XUSDT","fundingTime":1609459200011,"fundingRate":"0.01","markPrice":"10.7"}]'
        with patch.object(Path, 'read_bytes', return_value=payload):
            with self.assertRaises(ValueError):
                b.load_api(a, b.BASE, dict(rec, sha256='0'*64))
            rec['sha256'] = sha256(payload).hexdigest()
            with self.assertRaises(AssertionError):
                b.load_api(a, b.BASE, dict(rec, sym='YUSDT'))
            with self.assertRaises(ValueError):
                b.load_api(a, b.BASE+b.STEP, rec)
            self.assertEqual(b.load_api(a, b.BASE, rec), (1, 0, [(0, 10.7)]))
        with patch.object(Path, 'read_bytes', return_value=b'[]'):
            rec.update(rows='0', sha256=sha256(b'[]').hexdigest(), status='empty')
            empty = matrix()
            self.assertEqual(b.load_api(empty, b.BASE, rec), (0, 0, []))
            self.assertTrue(np.isnan(empty).all())

    def test_daily_no_overwrite(self):
        a = matrix(288)
        b.place(a, '2021-01', '5m', b.parse_csv(kline()+kline(offset=b.STEP*2), '5m'), b.BASE)
        fee = b.parse_csv(settlement(b.STEP+7), 'fundingRate')
        b.place(a, '2021-01', 'fundingRate', fee, b.BASE)
        rates = a[:,b.RATE].copy()
        stats = {'2021-01': {'5m': 2}}
        request = {'2021-01-01':dict(matched='1', missing_requested='1', bytes='1', sha256='', status='ok',
                                     header='1', rows='2')}
        with self.assertRaises(ValueError):
            b.fill_days(a, b.BASE, 'XUSDT', stats, {})
        for q in ['11', '10.5']:
            patchdata = b.parse_csv(kline(quote=q)+kline(offset=300000), '5m')
            with patch.object(b, 'read_zip', return_value=patchdata):
                if q == '11':
                    with self.assertRaises(ValueError):
                        b.fill_days(a, b.BASE, 'XUSDT', stats, request)
                else:
                    b.fill_days(a, b.BASE, 'XUSDT', stats, request)
        np.testing.assert_equal(a[:, b.RATE], rates)
        self.assertEqual(stats['2021-01']['daily_overlaps'], 1)
        self.assertEqual(stats['2021-01']['daily_filled'], 1)
        self.assertEqual(a[1,b.Q], 10.5)

    def test_offline_gap_reasons(self):
        a = matrix()
        a[[1, 3, 4], b.O] = 10.0
        a[[0, 2, 5], b.RATE] = 0.0001
        holes, fees = v.audit_gaps('XUSDT', a)
        self.assertEqual(holes, [('XUSDT', 2, 3, '2021-01-01T00:10Z', '2021-01-01T00:15Z', 1, 1)])
        self.assertEqual([r[4] for r in fees], ['before_first_bar', 'internal_gap', 'after_last_bar'])

    def test_offline_audit_catches_single_cell(self):
        data = matrix()
        expected = data.copy()
        v.check_matrix('XUSDT', '2021-01', data, expected)
        for j in range(11):
            data[5, j] = 0
            with self.assertRaises(AssertionError):
                v.check_matrix('XUSDT', '2021-01', data, expected)
            data[5, j] = np.nan


class Archived(unittest.TestCase):
    def test_archived_volume_anomalies(self):
        sym, month = 'ALICEUSDT', '2023-09'
        src = {(r['month'], r['field']): r for r in b.rows(b.HISTORY / 'manifest.csv')
               if r['sym'] == sym and r['month'] == month}
        outliers = []
        off, alt, _ = v.recompute_month(sym, month, src, outliers)
        self.assertEqual(len(outliers), 2)
        a = matrix(len(alt))
        for r in src.values():
            z = b.source_table(b.Source(**r), b.HISTORY / 'raw')
            b.place(a, month, r['field'], z, b.ms(month))
        b.finalize(a)
        v.check_matrix(sym, month, a, alt)
        for record in outliers:
            i = record[1]-off
            self.assertTrue(np.isnan(a[i, [5, 9, 10]]).all())
            self.assertTrue(np.isfinite(a[i, :5]).all())
            self.assertGreater(record[-1], 0)

    def test_actual_bytes_against_independent_parser(self):
        raw = b.HISTORY / 'raw'
        day = defaultdict(dict)
        api = defaultdict(dict)
        keys = defaultdict(dict)
        items = defaultdict(list)
        samples = [('BTCUSDT', '2021-01'), ('ICPUSDT', '2021-05'), ('BTCSTUSDT', '2022-01'),
                   ('FILUSDT', '2022-02'), ('ICPUSDT', '2022-09'), ('BNXUSDT', '2023-02')]
        wanted = {s for s, _ in samples}
        # Adjacent months identify true gaps that cross month boundaries.
        for r in b.rows(b.HISTORY / 'manifest.csv'):
            sym = r['sym']
            if sym in wanted and r['month'] <= '2023-03':
                keys[sym][r['month'],r['field']] = r
                items[sym].append(b.Source(**r))
        for r in b.rows(b.HISTORY / 'daily_manifest.csv'):
            sym = r['sym']
            if sym in wanted and r['month'] <= '2023-03':
                keys[sym][r['date'],'daily'] = r
                day[sym][r['date']] = r
        for r in b.rows(b.HISTORY / 'api_manifest.csv'):
            sym = r['sym']
            if sym in wanted and r['month'] <= '2023-03':
                keys[sym][r['month'],'api'] = r
                api[sym][r['month']] = r
        for sym in sorted(wanted):
            a = matrix(b.SIZE)
            stats = defaultdict(dict)
            for sx in items[sym]:
                z = b.source_table(sx, raw)
                b.place(a, sx.month, sx.field, z, b.BASE)
                stats[sx.month][sx.field] = len(z[next(iter(z))])
            b.fill_days(a, b.BASE, sym, stats, day[sym])
            for r in api[sym].values():
                _, _, marks = b.load_api(a, b.BASE, r)
                self.assertEqual(marks, [])
            b.finalize(a)
            for s, month in samples:
                if s == sym:
                    with self.subTest(sym=sym, month=month):
                        off, expected, rec = v.recompute_month(s, month, keys[sym])
                        self.assertTrue(rec['rows'] > 0)
                        v.check_matrix(s, month, a[off:off+len(expected)], expected)
                        if s == 'BTCSTUSDT':
                            self.assertEqual((rec['liquid'], rec['funding_rates']), (0, 0))
                        if s == 'FILUSDT':
                            self.assertEqual(rec['daily_filled'], 864)
                        if s == 'ICPUSDT' and month == '2022-09':
                            self.assertEqual((rec['daily_overlaps'], rec['daily_unresolved']), (258, 1470))
                        if s == 'BNXUSDT':
                            self.assertEqual((rec['daily_overlaps'], rec['daily_unresolved']), (111, 177))


if __name__ == '__main__':
    unittest.main(verbosity=2)
