"""Synthetic cases for availability, cadence and causality; no market observations."""
import unittest
import numpy as np
if __package__:
    from .causal import compute
    from .audit import validate_full
else:
    from causal import compute
    from audit import validate_full


def sparse(positions, n=None):
    if n is None:
        n=positions[-1]+2 if len(positions) else 48
    r=np.full(n,np.nan)
    r[positions]=(np.arange(len(positions))-1)*.00025
    return r


def scalar(prefix):
    known=[i for i,x in enumerate(prefix) if np.isfinite(x)]
    value=dict(last=np.nan,previous=np.nan,age=np.nan,period=np.nan,eta=np.nan,stable=False)
    if known:
        value.update(last=prefix[known[-1]],age=len(prefix)-known[-1])
    if len(known)>=2:
        value["previous"]=prefix[known[-2]]
    if len(known)>=3:
        a,b,c=known[-3:]
        if (c-b)==(b-a) and (c-b) in (12,24,48,96) and c+(c-b)>len(prefix):
            value.update(period=c-b,eta=(c-b)-value["age"],stable=True)
    return value


class ClockTests(unittest.TestCase):
    def test_empty(self):
        result=compute([])
        self.assertEqual(len(result),6)
        self.assertTrue(all(v.shape==(0,) for v in result.values()))
        validate_full(np.array([]),result)

    def test_invalid(self):
        for invalid in ([[1.,2.]],12.0,None,np.array([1+2j]),["bad"]):
            with self.assertRaises(ValueError):
                compute(invalid)

    def test_warmup(self):
        p=compute(sparse([0,12,24,36]))
        self.assertFalse(p["stable"][:25].any())
        self.assertTrue(np.isnan(p["last"][0]))
        self.assertTrue(np.isnan(p["previous"][12]))
        self.assertTrue(p["stable"][25])
        self.assertEqual(p["age"][25],1)
        self.assertEqual(p["period"][25],12)
        self.assertEqual(p["eta"][25],11)

    def test_zero_is_a_settlement(self):
        r=sparse([0,12,24,36])
        r[24]=0.
        p=compute(r)
        self.assertTrue(p["stable"][25])
        self.assertEqual(p["last"][25],0.)
        self.assertEqual(p["previous"][25],0.)
        self.assertEqual(p["age"][25],1)

    def test_expiry(self):
        p=compute(sparse([4,16,28],90))
        self.assertEqual(p["eta"][39],1.)
        self.assertFalse(p["stable"][40:].any())
        self.assertTrue(np.isnan(p["period"][40:]).all())
        self.assertTrue(np.isnan(p["eta"][40:]).all())
        self.assertEqual(p["age"][-1],61.)

    def test_unseen_while_current(self):
        r=sparse([3,15,27,39,51])
        x=compute(r)
        self.assertEqual(x["last"][39],r[27])
        self.assertFalse(x["stable"][39])
        self.assertEqual(x["last"][40],r[39])
        self.assertTrue(x["stable"][40])

    def test_allowed_intervals(self):
        for k in (12,24,48,96):
            p=compute(sparse([0,k,k*2,k*3]))
            self.assertEqual(p["period"][k*2+1],k)
            self.assertEqual(p["eta"][k*3-1],1)
            self.assertEqual(p["stable"].sum(),k)

    def test_half_hour_and_nonstandard(self):
        for k in (1,6,11,13,36,72,120):
            p=compute(sparse([0,k,k*2,k*3,k*4]))
            self.assertFalse(p["stable"].any())
            self.assertTrue(np.isnan(p["period"]).all())

    def test_period_change(self):
        r=sparse([0,96,192,216,240,252,264])
        p=compute(r)
        self.assertEqual(p["eta"][216],72.)
        self.assertFalse(p["stable"][217:241].any())
        self.assertEqual(p["period"][241],24.)
        self.assertFalse(p["stable"][253:265].any())
        self.assertEqual(p["period"][265],12.)

    def test_opaque_future(self):
        a=sparse([1,25,49,73,80,91,102],132)
        left=compute(a)
        for i in range(len(a)):
            b=a.copy()
            b[i:]=.99
            right=compute(b)
            for k in left:
                np.testing.assert_array_equal(left[k][:i+1],right[k][:i+1])

    def test_read_only_f32(self):
        raw=np.full((76,11),np.nan,dtype="float32")
        raw[:,7]=sparse([0,12,24,36,48],len(raw))
        raw.setflags(write=False)
        p=compute(raw[:,7])
        self.assertEqual(p["last"][25],raw[24,7])
        self.assertFalse(any(np.shares_memory(v,raw) for v in p.values()))

    def test_nonfinite(self):
        raw=sparse([0,12,24,36,48])
        raw[24]=np.inf
        raw[25]=-np.inf
        p=compute(raw)
        self.assertFalse(p["stable"].any())
        self.assertEqual(p["age"][36],24.)

    def test_independent_scalar_reference(self):
        rng=np.random.default_rng(700123)
        gaps=rng.choice([6,12,24,36,48,96],size=50)
        r=sparse([0,*np.cumsum(gaps)])
        p=compute(r)
        oracle=[scalar(r[:i]) for i in range(len(r))]
        for k,values in p.items():
            np.testing.assert_array_equal(values,[row[k] for row in oracle])
        validate_full(r,p)

    def test_missed_early_and_late(self):
        r=sparse([0,12,24,30,42,54,78,102],150)
        _,_,begin,stop,due,nxt=validate_full(r,compute(r))
        np.testing.assert_array_equal(begin,[25,55,103])
        np.testing.assert_array_equal(stop,[31,66,126])
        np.testing.assert_array_equal(due,[36,66,126])
        np.testing.assert_array_equal(nxt,[30,78,150])

    def test_censored_without_rollover(self):
        r=sparse([0,48,96],105)
        _,_,begin,stop,due,nxt=validate_full(r,compute(r))
        self.assertEqual((begin[0],stop[0],due[0],nxt[0]),(97,105,144,105))


if __name__=="__main__":
    unittest.main(verbosity=2)
