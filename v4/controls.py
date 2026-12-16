"""Ex-post conservative exposure check for suspected omitted funding settlements."""
from base import *


def suspected_windows():
    d=pd.read_csv(ROOT/"qa/funding_exceptions.csv")
    suspected={}
    for r in d.loc[d.category.eq("declared_long")].itertuples():
        if not (r.left_period==r.right_period and 0<r.left_period<r.gap_hours<=9):
            continue
        left=tick(r.left_utc)
        right=tick(r.right_utc)
        every=int(12*r.left_period)
        assert left+every<right
        suspected.setdefault(r.sym,[]).extend(range(left+every,right,every))
    return {s:np.unique(values) for s,values in suspected.items()}


def worst(z,marks):
    if not len(z):
        return dict(suspected=0,gap_floor=0.)
    hit=np.zeros(len(z),dtype=bool)
    for s,loc in z.groupby("sym",observed=True).indices.items():
        if s in marks:
            clock=marks[s]
            hit[loc]=(clock.searchsorted(z.enter.values[loc],side="right")<
                      clock.searchsorted(z.leave.values[loc],side="right"))
    return dict(suspected=int(hit.sum()),gap_floor=np.where(hit,np.minimum(z.pnl,-z.nominal),z.pnl).sum()/ledger.CASH)
