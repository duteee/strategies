"""Boundary, direction, trigger and timing counterfactual tests using only synthetic paths."""
from fit8 import label,assign8,TARGETS
from run8 import *
from labels7 import outcome
import unittest
class Test(unittest.TestCase):
    t=121
    def make(self):
        a=np.ones((221,11))
        a[:,Q]=500000
        a[:,RATE]=np.nan
        a[self.t-6,RATE]=0.
        return a
    def eval(self,a):
        return label(a,np.array([self.t]))[0]
    def test_constant(self):
        np.testing.assert_allclose(self.eval(self.make()),[-.002,-.002,0.,0.]*2,atol=1e-12)
    def test_debit(self):
        for side in (-1,1):
            a=self.make()
            a[self.t+6,RATE]=.005*side
            y=self.eval(a).reshape(2,4)
            np.testing.assert_allclose(y[int(side==1)],[-.007,-.002,-.005,-.005],atol=1e-12)
            np.testing.assert_allclose(y[int(side!=1)],[-.002,-.002,0.,0.],atol=1e-12)
    def test_boundary(self):
        a=self.make()
        a[self.t+2,RATE]=.008
        a[self.t+7,RATE]=-.005
        np.testing.assert_allclose(self.eval(a),[-.007,-.002,-.005,-.005,-.002,-.002,0.,0.],atol=1e-12)
    def test_after_horizon(self):
        a=self.make()
        ref=self.eval(a)
        a[self.t+75:]=np.nan
        np.testing.assert_array_equal(ref,self.eval(a))
    def test_no_exit_price(self):
        a=self.make()
        a[self.t+7,VW]=np.nan
        self.assertTrue(np.isnan(self.eval(a)).all())
    def test_early_incomplete(self):
        a=self.make()
        self.assertTrue(np.isnan(label(a,np.array([110]))).all())
        self.assertTrue(np.isfinite(outcome(a,np.array([115]),67)).all())
    def test_reference(self):
        a=self.make()
        a[80,RATE]=0.
        rng=np.random.default_rng(129)
        a[:,VW]=a[:,C]=np.exp(np.cumsum(rng.normal(0.,.04,len(a))))
        a[self.t+6,RATE]=-.006
        t=np.arange(110,140)
        y=label(a,t)
        for side,i,j in ((-1,0,9),(1,4,2)):
            np.testing.assert_allclose(y[:,i],outcome(a,t,5)[:,j],atol=1e-9)
            np.testing.assert_allclose(y[:,i+1]+y[:,i+2],outcome(a,t,72)[:,j],atol=1e-9)
            ratio=a[t+7,VW]/a[t+2,VW]
            np.testing.assert_allclose(y[:,i+1],outcome(a,t+5,67)[:,j]*ratio,atol=1e-9)
    def test_calibration(self):
        df=pd.DataFrame(dict(t=np.arange(40),spanS=.003,waitS=.004,leadS=-.005,stayS=-.002,pred=-.006))
        a=assign8(df,30,-1)
        self.assertTrue(df.SwitchS.eq(0).all() and df.exitS.all())
        df.loc[30:,"waitS"]=1.
        self.assertEqual(a,assign8(df,30,-1))
        self.assertTrue(df.SwitchS.iloc[30:].lt(0).all())
    def test_enter(self):
        df=pd.DataFrame(dict(t=[1,5],defer=[True,False],eta=6))
        for key,delta in [("SwitchS",[5,0]),("ExitS",[0,0]),("LateL",[5,5]),("NowL",[0,0])]:
            for shock in [False,True]:
                actual,wait=conditional_entries(key,df,shock)
                np.testing.assert_array_equal(wait,delta)
                np.testing.assert_array_equal(actual,df.t+delta+2+int(shock))
    def test_leave(self):
        x=pd.DataFrame(dict(t=[10,15],sym="X",pred=[-.003,.001],exitS=[True,False],exitL=[False,True]))
        book=exit_book(x)
        f=np.array
        for shock in [False,True]:
            actual=ledger7.forced("X",f([9,9,11]),f([11,11,13])+int(shock),f([40]*3),f([-1,1,-1]),book,shock)
            np.testing.assert_array_equal(actual,[14+int(shock),19+int(shock),40])
if __name__=="__main__": unittest.main(verbosity=2)
