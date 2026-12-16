"""Boundary checks for archive timestamps and exact panel placement."""
import unittest
from align import validate, millis
import numpy as np
ORIGIN=millis("2021-01-01")
HEAD="open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
def row(i,p=-.012,move=0,period=299999,high=.05,low=-.05):
    t=ORIGIN+i*300000+move
    return f"{t},0,{high},{low},{p},0,{t+period},0,60,0,0,0\n"
def fixture(*lines):
    return validate(''.join(lines).encode(),ORIGIN,2,8)
class Premium(unittest.TestCase):
    def test_unix_millisecond(self):
        self.assertEqual(ORIGIN,1609459200000)
        self.assertEqual(millis("2024-07-01"),1719792000000)
        self.assertEqual(millis("2026-12-14")-millis("2024-07-01"),258048*300000)
    def test_header_absent_and_present(self):
        for head in ("",HEAD):
            x,y,r=fixture(head,row(3),row(7,0))
            np.testing.assert_array_equal(x,[3,7])
            np.testing.assert_array_equal(y,np.array([-.012,0],dtype='float32'))
            self.assertEqual(r["zeros"],1)
    def test_missing_not_carried(self):
        x,y,r=fixture(row(2,.01),row(4,-.001))
        out=np.full(8,np.nan)
        out[x]=y
        self.assertTrue(np.isnan(out[[0,1,3,5,6,7]]).all())
        self.assertLess(out[4],0)
    def test_future_cannot_change_past(self):
        x,y,_=fixture(row(2),row(3),row(5,-.03))
        a,b,_=fixture(row(2),row(3),row(5,.03))
        np.testing.assert_array_equal(x[x<=3],a[a<=3])
        np.testing.assert_array_equal(y[x<=3],b[a<=3])
    def test_endpoints(self):
        x,_,r=fixture(row(1),row(2),row(7),row(8))
        np.testing.assert_array_equal(x,[2,7])
        self.assertEqual(r['bad_open'],2)
    def test_duplicate_reject_observations(self):
        x,_,r=fixture(row(4),row(4),row(2),row(6,.03),row(6,-.03))
        np.testing.assert_array_equal(x,[2])
        self.assertEqual(r['duplicate'],4)
    def test_misalignment(self):
        x,_,r=fixture(row(3,move=1),row(4,move=-1),row(6))
        np.testing.assert_array_equal(x,[6])
        self.assertEqual(r['bad_open'],2)
    def test_invalid_close(self):
        x,_,r=fixture(row(2,period=300000),row(3,period=1),row(4))
        np.testing.assert_array_equal(x,[4])
        self.assertEqual(r['bad_close_time'],2)
    def test_nonfinite(self):
        x,_,r=fixture(row(2,p='inf'),row(3,p='nan'),row(5),row(6,low='-inf'))
        np.testing.assert_array_equal(x,[5])
        self.assertEqual(r['nonfinite'],3)
    def test_price_outside(self):
        x,_,r=fixture(row(2,p=-.10),row(3,p=.10),row(4,p=.005))
        np.testing.assert_array_equal(x,[4])
        self.assertEqual(r["violations"],2)
    def test_unsorted(self):
        x,y,r=fixture(row(5,.04),row(3,-.02))
        self.assertEqual(r["unsorted"],1)
        np.testing.assert_array_equal(x,[5,3])
        np.testing.assert_array_equal(y,np.array([.04,-.02],np.float32))
    def test_wrong_timezone_precision(self):
        x,_,r=fixture(row(2),row(6,move=8*60*60*1000),row(3,move=ORIGIN*999))
        np.testing.assert_array_equal(x,[2])
        self.assertEqual(r["bad_open"],2)
if __name__=="__main__":
    unittest.main(verbosity=2)