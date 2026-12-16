"""Fixed family grid. Do not add to this list after looking at any V2 profit and loss."""
from dataclasses import dataclass,asdict
import numpy as np
import pandas as pd
from data import DATA, CASE, WINDOWS, panel

FAMILIES = dict(fade="冲高偏离", fracture="高位失守", rebound="急跌回补", trend="放量延续",
                carry="拥挤与资金费", model="截面回归")
HORIZONS=(144,288)

@dataclass(frozen=True)
class Rule:
    family:str
    spec:int
    hours:int

    @property
    def key(self):
        return f"{self.family}-{self.spec}-{self.hours}h"

    @property
    def h(self):
        return 12*self.hours

    def record(self):
        return {**asdict(self),"key":self.key}


def grid():
    ans=[]
    for f in FAMILIES:
        specs=range(4)
        times=dict(fade=(12,24,48),fracture=(12,24,48),rebound=(1,4,12),
                   trend=(2,8,24),carry=(4,12,24),model=(12,24))[f]
        ans.extend(Rule(f,i,h) for i in specs for h in times)
    return ans


def population(tag,case=False):
    left,right=WINDOWS[tag]
    src=DATA/panel(tag)
    file=src/("case.parquet" if case else "events.parquet")
    x=pd.read_parquet(file)
    x=x[(x.t>=left)&(x.t<right)].reset_index(drop=True)
    assert (x.sym.eq(CASE)==case).all()
    if case:
        x=x[x.t>=left].reset_index(drop=True)
    return x


def select(x,rule):
    """Returns prospective orders. No future return, per-symbol history or label in any rule."""
    f,i=rule.family,rule.spec
    sign=-1
    score=x.hour_amt
    if f=="fade":
        allowed=(x.rel288>.10)&(x.up>.20)&(x.rate>=-.002)
        mask=[
            (x.residual>.08)&(x.vr>1.5),
            (x.up>.40)&(x.span4>.12),
            (x.vwap_gap>.10)&(x.vr>3)&(x.draw<-.015),
            (x.rel288>.25)&(x.clv>.7)&(x.residual>.025)
        ][i]&allowed
        score=x.residual+x.rel288
    elif f=="fracture":
        allowed=(x.draw<-.06)&(x.peak_age>=6)&(x.rate>-.0025)&(x.run>.22)
        mask=[
            (x.rel12<-.025)&(x.residual<-.025),
            (x.draw<-.14)&(x.clv<.4)&(x.r3<0),
            (x.rel48<-.04)&(x.r12>.01)&(x.vr<2),
            (x.run>.40)&(x.vwap_gap<0)&(x.clv<.45)
        ][i]&allowed
        score=-x.draw+x.run
    elif f=="rebound":
        sign=1
        allowed=(x.draw<-.08)&(x.rel12<-.04)
        mask=[
            (x.clv<.12)&(x.vr>2),
            (x.residual<-.12)&(x.r3<-.03),
            (x.rel12<-.08)&(x.surge>2)&(x.body>0),
            (x.vol48>.07)&(x.rate<-.0005)&(x.clv<.35)
        ][i]&allowed
        score=-x.rel12
    elif f=="trend":
        sign=1
        allowed=(x.rel12>.025)&(x.clv>.75)&(x.vr>1.5)&(x.rate<=.0005)
        mask=[
            (x.rel288>.10)&(x.vr>4)&(x.residual>.02),
            (x.trend>.08)&(x.vwap_gap>.03)&(x.up<.4),
            (x.r3>.025)&(x.run>.3)&(x.hour_amt>5e6),
            (x.residual>0)&(x.rate<-.001)&(x.draw>-.04)
        ][i]&allowed
        score=x.rel12*x.vr
    elif f=="carry":
        sign=[1,1,-1,-1][i]
        mask=[
            (x.rate<=-.003)&(x.rate_age<=6)&(x.rel288>.05),
            (x.rate<=-.005)&(x.rel48<0),
            (x.rate>=.0005)&(x.run>.22)&(x.r12<0),
            (x.rate>=.0001)&(x.span24>.3)&(x.rel288>.08)&(x.clv<.5)
        ][i]
        score=x.rate*(-sign)
    elif f=="model":
        p=x[f"pred{rule.h}"]
        z=x[f"cut{rule.h}"]
        sign=np.where(p>0,1,-1)
        mask=[p <= -z, p>=z, p.abs()>=z, (p.abs()>=z*1.5)&(x.span24>.25)][i]
        score=p.abs()
    else:
        raise ValueError(f)
    use=x.loc[mask,["sym","t","px","depth","amount","vol288"]].copy()
    use["side"]=sign if np.isscalar(sign) else sign[mask]
    use["priority"]=score.loc[mask].to_numpy()
    return use.sort_values(["t","priority","sym"],ascending=[True,False,True]).reset_index(drop=True)
