"""Reconcile realized legs, timing increments, interval risk and post-hoc attribution. Cannot change candidates."""
from rules7 import *
import ledger7
from scipy.stats import beta
from qlib.contrib.evaluate import risk_analysis

def load(tag,k,what="trades"):
    return pd.read_parquet(OUT/tag/f"{k}_{what}.parquet")

def uncertainty(p):
    # Clopper-Pearson for the raw tail count before adding the plus-one pseudocount.
    n=b.inference.N
    k=int(round(p*(n+1)-1))
    assert 0<=k<=n
    return (beta.ppf(.025,k,n+1-k) if k else 0., beta.ppf(.975,k+1,n-k) if k<n else 1.)

def align(tag,keys,fees,paired,paths):
    for j,(better,base) in enumerate(PAIR):
        a,c=keys[better],keys[base]
        row=dict(tag=tag,model=better,baseline=base,matched=j<5)
        for key,out in (("price","price"),("funding","funding"),("fees","cost"),("penalty","penalty"),("pnl","net")):
            s=-1 if key in ("fees","penalty") else 1
            row[out]=float(s*(a[key].sum()-c[key].sum())/CASH)
        row["stress"]=(load(tag,better,"stress").pnl.sum()-load(tag,base,"stress").pnl.sum())/CASH
        np.testing.assert_allclose(row["net"],sum(row[k] for k in ("price","funding","cost","penalty")),atol=1e-11)
        if j<5:
            cols=SYMT+["qty","enter","leave","price","funding","fees","penalty","pnl","wait","fee_exit","nominal","side"]
            x=a[cols].merge(c[cols],on=SYMT,how="outer",suffixes=("_a","_b"),indicator=True,validate="one_to_one")
            f=x._merge=="both"
            for col in ("qty","side"):
                np.testing.assert_array_equal(x.loc[f,col+"_a"],x.loc[f,col+"_b"])
            changed=f&((x.enter_a!=x.enter_b)|(x.leave_a!=x.leave_b))
            x["diff"]=x.pnl_a.fillna(0.)-x.pnl_b.fillna(0.)
            np.testing.assert_allclose(x["diff"].sum()/CASH,row["net"],atol=1.e-10)
            row.update(shared=int(f.sum()),a_only=int(x._merge.eq("left_only").sum()),b_only=int(x._merge.eq("right_only").sum()),
                changed=int(changed.sum()),improved=int((changed&x["diff"].gt(0)).sum()),
                common_net=x.loc[f,"diff"].sum()/CASH,common_changed=x.loc[changed,"diff"].sum()/CASH)
            x.to_parquet(DIAG/f"{tag}_{better}_{base}.parquet",index=False)
        paired.append(row)
    # Decompose a negative funding crossing. Both sides use the same entry quantities.
    for direction,bef,aft in ((-1,"CrossS","WaitS"),(1,"CrossL","WaitL")):
        x=keys[bef].copy()
        y=keys[aft].copy()
        z=x.merge(y[SYMT+["enter","leave","pnl","p0","funding"]],on=SYMT,how="left",suffixes=("","_after"),validate="one_to_one")
        z["anchor"]=z.t+6
        assert z.enter.eq(z.t+2).all() and z.enter_after.dropna().eq(z.loc[z.enter_after.notna(),"anchor"]+1).all()
        z["rate"]=np.nan
        z["anchor_cash"]=0.
        for s,loc in z.groupby("sym",sort=False).indices.items():
            a=bars(source(tag),s)
            i=z.anchor.to_numpy()[loc]-START[source(tag)]
            r=a[i,RATE].astype(float)
            m=a[i,MARK].astype(float)
            z.loc[loc,"rate"]=r
            z.loc[loc,"anchor_cash"]=np.where(z.leave.to_numpy()[loc]>=z.anchor.to_numpy()[loc],
                        -direction*z.qty.to_numpy()[loc]*np.nan_to_num(r*m),0.)
        z["paid_risk"]=z.leave.ge(z.anchor)
        z["price_to_after"]=z.p0_after/z.p0-1.
        z["diff"]=z.pnl-z.pnl_after.fillna(0.)
        z.to_parquet(DIAG/f"{tag}_{bef}_settlement.parquet",index=False)
        for bucket,lo,hi in [("all",0,np.inf),("5-10",0,10),("10-30",10,30),("30-100",30,100),("100+",100,np.inf)]:
            fee=-z.pred*1.e4
            q=z[(fee>=lo)&(fee<hi)]
            w=q[q.p0_after.notna()]
            if not len(q): continue
            fees.append(dict(tag=tag,key=bef,bucket=bucket,n=len(q),matched=len(w),miss_rate=int(q.rate.isna().sum()),
               still=int(q.paid_risk.sum()),negative=int(q.rate.lt(0).sum()),pred=float(q.pred.mean()*10000),
               actual=float(q.rate.mean()*10000),mean_price=w.price_to_after.mean()*10000,
               med_price=w.price_to_after.median()*10000,anchor=q.anchor_cash.sum()/CASH,carry=q.funding.sum()/CASH,
               early=q.pnl.sum()/CASH,deferred=q.pnl_after.sum()/CASH,diff=q["diff"].sum()/CASH))
        if direction==-1:
            z=z[z.p0_after.notna()].copy().reset_index(drop=True)
            points=np.arange(-12,14)
            g=np.full((len(z),len(points)),np.nan)
            for s,loc in z.groupby("sym",sort=False).indices.items():
                a=bars(source(tag),s)
                u=z.anchor.to_numpy()[loc]-START[source(tag)]
                i=u[:,None]+points
                ok=(i>=0)&(i<len(a))
                value=a[np.clip(i,0,len(a)-1),VW].astype(float)
                g[loc]=np.where(ok&(value>0),value/z.p0.to_numpy()[loc,None]-1,np.nan)
            for j,n in enumerate(points):
                u=g[:,j]
                paths.append(dict(tag=tag,minutes=n*5,n=int(np.isfinite(u).sum()),mean=np.nanmean(u),median=np.nanmedian(u),
                     p25=np.nanquantile(u,.25),p75=np.nanquantile(u,.75)))

def boundary(z,tag):
    # Only adverse possible differences at the entry/exit candle; even if stamp uncertain.
    loses=np.zeros(len(z))
    counts=0
    for symbol,ix in z.groupby("sym",sort=False).indices.items():
        a=bars(source(tag),symbol)
        for col,sign in (("enter",1.),("leave",-1.)):
            j=z[col].values[ix]-START[source(tag)]
            rate=a[j,RATE].astype(float)
            mark=a[j,MARK].astype(float)
            credit=-z.side.values[ix]*z.qty.values[ix]*np.nan_to_num(rate*mark)
            loses[ix]+=np.maximum(-sign*credit,0.)
            counts+=int(np.isfinite(rate).sum())
    return counts,(z.pnl.sum()-loses.sum())/CASH

def fight():
    case=scores("case")
    mixed=pd.concat([scores("test"),case],ignore_index=True)
    out=[]
    for k in LABELS:
        q,_=ledger7.plan(mixed,k,"test")
        z=q[q.sym.eq(CASE)].reset_index(drop=True)
        f,c,_=ledger7.replay(z,k,"case")
        f.to_parquet(DIAG/f"fight_{k}.parquet",index=False)
        a=load("case",k)
        rec=dict(key=k,signals=int(case[k].ne(0).sum()),isolated=len(a),filled=len(f),net=c.pnl.sum(),longs=0,shorts=0,first="")
        if len(f):
            rec.update(longs=int(f.side.gt(0).sum()),shorts=int(f.side.lt(0).sum()),first=f.signal_utc.iloc[0])
        out.append(rec)
    pd.DataFrame(out).to_csv(DIAG/"fight.csv",index=False)

def funding_by_cycle(tag):
    x=pd.read_parquet(DIAG/(tag+"_CrossS_settlement.parquet"))
    y=pd.read_parquet(DIAG/(tag+"_CrossL_settlement.parquet"))
    pd.testing.assert_frame_equal(x[SYMT+["qty"]],y[SYMT+["qty"]])
    x["long_diff"]=y["diff"]
    a=scores(tag)[SYMT+["period","ready"]]
    x=x.merge(a,on=SYMT,how="left",validate="one_to_one")
    assert x.period.notna().all()
    rows=[]
    for h,f in x.groupby("period"):
        w=f.dropna(subset="p0_after")
        rows.append(dict(tag=tag,hours=h/12,n=len(f),common=len(w),missing_rate=f.rate.isna().sum(),
            fallback=int(f.ready.eq(0).sum()),actual=f.rate.mean()*10000,pred=f.pred.mean()*10000,
            price=w.price_to_after.mean()*10000,negative=float(f.rate.lt(0).mean()),
            wait_s=-f["diff"].sum()/CASH,cross_l=f.long_diff.sum()/CASH,
            per_usd_short=-w["diff"].sum()/w.nominal.sum()*10000))
    return rows

def analyse():
    stats=[]
    paired=[]
    flows=[]
    clock=[]
    curve=[]
    cycles=[]
    mc=[]
    for tag in TAGS:
        tab=pd.read_csv(OUT/(tag+".csv"))
        tr={}
        for r in tab.itertuples():
            z=load(tag,r.key)
            tr[r.key]=z
            d=pd.read_csv(OUT/tag/(r.key+"_daily.csv"))
            q=risk_analysis(d.net,N=365,freq=None,mode="sum").risk
            np.testing.assert_allclose([q["mean"]*len(d),q.information_ratio],[r.ret,r.sharpe_daily],atol=1e-10)
            stats.append(dict(tag=tag,key=r.key,**q.to_dict()))
            assert len(z)==r.n and not z.sym.eq(CASE).any()
            np.testing.assert_allclose(z.price,(z.p1-z.p0)*z.qty*z.side,atol=1.e-8)
            np.testing.assert_allclose(z.pnl,z.price+z.funding-z.fees-z.penalty,atol=1.e-8)
            n,stress=boundary(z,tag)
            clock.append(dict(tag=tag,key=r.key,n=r.n,enter_or_exit=n,worse=stress,delta=stress-r.ret))
            if tag!="valid":
                key=max(b.inference.PRIMARY,key=lambda k:getattr(r,k))
                lo,hi=uncertainty(r.raw)
                mc.append(dict(tag=tag,key=r.key,metric=key,p=r.raw,lo=lo,hi=hi,holm=r.holm))
        align(tag,tr,flows,paired,curve)
        cycles.extend(funding_by_cycle(tag))
    for name,rows in [("qlib",stats),("changes",paired),("funding",flows),("boundary",clock),("cycle",cycles),("clock_path",curve),("monte_carlo",mc)]:
        pd.DataFrame(rows).to_csv(DIAG/f"{name}.csv",index=False)
    fight()
    print("Verified",len(stats),"Qlib checks and",len(paired),"comparisons",flush=True)
if __name__=="__main__":
    analyse()
