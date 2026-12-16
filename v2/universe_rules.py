"""Second batch fixed before 2026. Cross-sectional ranks at the top of each UTC hour."""
import pandas as pd
import numpy as np
import rules, clock_rules

FAMILIES={**rules.FAMILIES,"clock":"结算时段","cross":"同刻相对强弱"}


def grid():
    return (rules.grid()+clock_rules.grid()+
            [rules.Rule("cross",spec,h) for spec in range(8) for h in (6,24)])


def relative(x,rule):
    # At least four eligible names at this time. No knowledge of other hours.
    z=x[(x.t+1)%12==0].copy()
    z=z[z.groupby("t").t.transform("size")>=4].copy()
    i=rule.spec
    s=(z.rel48/z.vol48.clip(lower=.02),z.rel288/z.vol288.clip(lower=.06),
       z.residual/z.vol288.clip(lower=.06),z.rel12/z.vol48.clip(lower=.02))[i//2]
    # Contrarian even specifications, continuation odd specifications.
    score=s if i%2 else -s
    m=score.groupby(z.t).transform("max")
    n=score.groupby(z.t).transform("min")
    side=np.where((score==m)&(m>0),1,np.where((score==n)&(n<0),-1,0))
    use=(side!=0)&(s.abs()>=.5)&(side*z.rate<=.0005)
    ans=z.loc[use,["sym","t","px","depth","amount","vol288"]].copy()
    ans["side"]=side[use]
    ans["priority"]=s.abs().loc[use]
    return ans.sort_values(["t","priority","sym"],ascending=[True,False,True]).reset_index(drop=True)


def select(x,rule):
    if rule.family=="clock":
        return clock_rules.select(x,rule)
    if rule.family=="cross":
        return relative(x,rule)
    return rules.select(x,rule)
