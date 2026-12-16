"""Reconcile every early liquidation to the first 15 minutes and the subsequent foregone holding period."""
from base8 import *
def reconcile(tag,side):
    def load(d,k):
        return pd.read_parquet(d/tag/(k+"_trades.parquet"))
    k="Exit"+side
    new=load(RESULT,k)
    ref=load(OUT,BASE[side])
    # Only the exit mechanism differs. No missing entry or reassignment allowed.
    m=new.merge(ref,on=SYMT,suffixes=("_a","_b"),validate="one_to_one")
    assert len(m)==len(new)==len(ref)
    for key in ["enter","side","p0","qty"]:
        np.testing.assert_array_equal(m[key+"_a"],m[key+"_b"])
    assert (m.leave_a<=m.leave_b).all()
    diff=m[m.leave_a<m.leave_b]
    assert diff.fee_exit_a.all()
    src=source(tag)
    rows=[]
    for r in diff.itertuples():
        a=bars(src,r.sym)
        start=int(r.leave_a)-START[src]
        last=int(r.leave_b)-START[src]
        j=min(last,start+3)
        mid=r.p1_b if j==last else float(a[j,VW])
        assert np.isfinite(mid) and mid>0
        # Early minus hold. Close-out at start avoids the following signed cash flows.
        rates=a[start+1:j+1,RATE].astype(float)
        prices=a[start+1:j+1,MARK].astype(float)
        delta=r.side_a*r.qty_a
        price=(r.p1_a-mid)*delta
        carry=np.nansum(rates*prices)*delta
        row=dict(tag=tag,key=k,sym=r.sym,t=r.t,leave=r.leave_a,original_leave=r.leave_b,
                 expected=r.leave_a+2,full_segment=j==start+3,price15=price,fee15=carry,
                 after_price=r.price_a-r.price_b-price,after_fee=r.funding_a-r.funding_b-carry,
                 costs=r.fees_b-r.fees_a+r.penalty_b-r.penalty_a,net=r.pnl_a-r.pnl_b)
        rows.append(row)
    d=pd.DataFrame(rows)
    money=["price15","fee15","after_price","after_fee","costs"]
    np.testing.assert_allclose(d[money].sum(axis=1),d.net,atol=1.e-7)
    np.testing.assert_allclose(d.net.sum(),new.pnl.sum()-ref.pnl.sum(),atol=1.e-6)
    d.to_parquet(HOME/"diagnostics"/f"{tag}_{k}_early.parquet",index=False)
    return dict(tag=tag,key=k,flags=int(new.fee_exit.sum()),changed=len(diff),full=int(d.full_segment.sum()),
        won=int((d.net>0).sum()),**{c:d[c].sum()/CASH for c in [*money,"net"]})
if __name__=="__main__":
    require(SPEC,PRED,LOCK,DONE)
    df=pd.DataFrame([reconcile(tag,side) for tag in TAGS for side in ("S","L")])
    df.to_csv(HOME/"diagnostics/early.csv",index=False)
    print(df.to_string(index=False))
