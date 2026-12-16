"""5m cash ledger. Entry queue and all trading decisions operate without an outcome column."""
from rules7 import *
from unittest.mock import patch

def plan(x,k,tag):
    lo,hi=WINS[tag]
    score=x[k].astype(float)
    assert np.isfinite(score).all()
    use=score.ne(0.)
    q=x.loc[use,META+["fold","eta","pred","ready"]].copy()
    q["side"]=np.sign(score[use]).astype("int8")
    q["priority"]=score[use].abs()
    q=q.sort_values(["t","priority","sym"],ascending=[True,False,True]).reset_index(drop=True)
    q["t"]-=lo
    assert q.t.ge(0).all()
    h=horizon(k)
    z,audit=b.ledger.plan(q,(0,hi-lo),h)
    z["t"]+=lo
    assert z.groupby("sym").t.diff().dropna().ge(h+3).all()
    return z,dict(signals=len(q),planned=len(z),**audit)

@lru_cache(2)
def notices(src):
    f=pd.read_parquet(DATA/f"{src}_schedule.parquet",columns=["sym","t","pred"])
    # Table t is the decision candle E-6, not the settlement E.
    out={}
    for sign in (1,-1):
        for sym,g in f[sign*f.pred>=.0005].groupby("sym",sort=False):
            tt=g.t.to_numpy()
            assert (np.diff(tt)>0).all()
            out[sym,sign]=tt
    return out

def entries(k,q,shock=False):
    # Signed payment: positive for a cost to this leg.
    lag=2+int(shock)
    defer=np.zeros(len(q),bool)
    if k in DEFER:
        assert q.eta.eq(6).all()
        defer[:]=True
    elif k in GATED:
        defer=(q.eta.between(3,6)&(q.side*q.pred).ge(.0005)).to_numpy()
    wait=np.where(defer,q.eta.fillna(0).to_numpy(dtype=int)-1,0)
    return q.t.to_numpy()+lag+wait,wait

def forced(sym,t,entry,expire,sign,advice,shock):
    # Announcement after the order decision, no earlier than the close of the next signal bar.
    # The exit may be pre-scheduled. Either side can stop independently before this deadline.
    end=expire.copy()
    for side in (-1,1):
        clock=advice.get((sym,side))
        if clock is None or not len(clock):
            continue
        ix=np.flatnonzero(sign==side)
        # For a deferred fill, only process a subsequent forecast that permits a positive holding interval.
        first=np.maximum(t[ix]+1,entry[ix]-3-int(shock))
        j=clock.searchsorted(first)
        valid=j<len(clock)
        loc=ix[valid]
        end[loc]=np.minimum(expire[loc],clock[j[valid]]+4+int(shock))
    assert (end>entry).all()
    return end

def lives(a,i,cap,side,lag):
    if not len(i):
        return np.zeros(0,dtype=int)
    assert (cap>0).all() and (i+cap<len(a)).all()
    ans=cap.copy()
    for j in range(0,len(i),512):
        sl=slice(j,j+512)
        ix=i[sl]
        length=cap[sl]
        u=np.arange(length.max())
        # No close beyond the currently chosen exit can affect the stopping decision.
        idx=ix[:,None]+np.minimum(u,length[:,None]-1)
        with np.errstate(divide="ignore",invalid="ignore"):
            path=side[sl,None]*(a[idx,C].astype(float)/a[ix,VW].astype(float)[:,None]-1.)
        hit=(path<=-.15)&(u<length[:,None])
        ans[sl]=np.minimum(length,np.where(hit.any(axis=1),hit.argmax(axis=1)+lag,length))
    return ans

def replay(z,k,tag,shock=False):
    lo,hi=WINS[tag]
    src=source(tag)
    offset=START[src]
    lag=2+int(shock)
    entry,wait=entries(k,z,shock)
    expire=z.t.to_numpy()+lag+horizon(k)
    side=z.side.to_numpy()
    t=z.t.to_numpy()
    book=notices(src) if k in GATED else {}
    btc=bars(src,"BTCUSDT")
    change,rel,slots,usd=np.zeros((4,hi-lo))
    rows=[]
    missing=[]
    with patch.object(b.ledger,"BAND",np.inf):
        for sym,indices in z.groupby("sym",observed=True,sort=False).indices.items():
            assert (sym==CASE)==(tag=="case")
            a=bars(src,sym)
            e,ends,s=entry[indices],expire[indices],side[indices]
            i=e-offset
            def horizon_for(orient):
                last=forced(sym,t[indices],e,ends,orient,book,shock)
                return lives(a,i,last-e,orient,lag),last
            hold,cap=horizon_for(s)
            if not shock:
                reverse,_=horizon_for(-s)
            for j,r in enumerate(z.iloc[indices].itertuples()):
                u=r.Index
                at,life=int(e[j]),int(hold[j])
                assert at==entry[u] and lo<=at<at+life<=ends[j]<hi
                res=b.ledger.trade(a,btc,int(i[j]),life,r.qty,r.side,shock)
                if res is None:
                    missing.append((r.sym,int(r.t)))
                    continue
                rec,d,bm=res
                assert len(d)==life+1
                span=slice(at-lo,at-lo+len(d))
                change[span]+=d
                rel[span]+=bm
                slots[span]+=1
                usd[span]+=rec["nominal"]
                if not shock:
                    opp=int(reverse[j])
                    if opp!=life:
                        rec["opposite"]=b.ledger.trade(a,btc,int(i[j]),opp,r.qty,-r.side,False)[0]["pnl"]
                    rec["reverse_exit"]=at+opp
                else:
                    rec.pop("opposite",None)
                rec.update(sym=r.sym,t=r.t,enter=at,leave=at+life,qty=r.qty,side=r.side,stage=r.stage,decision=r.px,
                    priority=r.priority,fold=r.fold,eta=r.eta,pred=r.pred,wait=int(wait[u]),deadline=int(ends[j]),
                    early=bool(at+life<ends[j]),fee_exit=bool(at+life==cap[j] and cap[j]<ends[j]),
                    price_exit=bool(at+life<cap[j]))
                rows.append(rec)
    assert slots.max()<=10 and len(rows)+len(missing)==len(z)
    f=pd.DataFrame(rows)
    if len(f):
        f=f.sort_values(["enter","sym"]).reset_index(drop=True)
        assert f.groupby("sym").leave.shift().fillna(lo-1).lt(f.enter).all()
        f["signal_utc"]=date(f.t+1)
        f["entry_start_utc"]=date(f.enter)
        f["exit_start_utc"]=date(f.leave)
        np.testing.assert_allclose([f.pnl.sum(),f.btc_net.sum()],[change.sum(),rel.sum()],atol=1.e-6)
    equity=CASH+change.cumsum()
    curve=pd.DataFrame(dict(utc=date(np.arange(lo+1,hi+1)),pnl=change,btc_net=rel,equity=equity,
        open_orders=slots.astype("int16"),nominal=usd,drawdown=equity/np.maximum.accumulate(np.maximum(equity,CASH))-1))
    return f,curve,missing

def run(x,k,tag,dest=OUT):
    folder=dest/tag
    folder.mkdir(exist_ok=True,parents=True)
    q,audit=plan(x,k,tag)
    z,c,err=replay(q,k,tag)
    q["missed"]=[(s,int(t)) in set(err) for s,t in zip(q.sym,q.t)]
    assert q.missed.sum()==len(err)
    q.to_parquet(folder/(k+"_orders.parquet"),index=False)
    z.to_parquet(folder/(k+"_trades.parquet"),index=False)
    row=b.ledger.describe(z,c,err)
    row.update(audit,key=k,tag=tag,hours=horizon(k)/12,longs=int(z.side.gt(0).sum()) if len(z) else 0,
          shorts=int(z.side.lt(0).sum()) if len(z) else 0,held=(z.leave-z.enter).mean()*5 if len(z) else 0.,
          deferred=int(z.wait.gt(0).sum()) if len(z) else 0,exited=int(z.fee_exit.sum()) if len(z) else 0,
          stops=int(z.price_exit.sum()) if len(z) else 0,penalty=z.penalty.sum()/CASH if len(z) else 0.,
          avg_exposure=float(c.nominal.mean()/CASH))
    if tag not in ("early","qlib"):
        stress,a,missed=replay(q,k,tag,True)
        stress.to_parquet(folder/(k+"_stress.parquet"),index=False)
        row.update(stress=a.pnl.sum()/CASH,stress_over=int(stress.share.gt(1).sum()) if len(stress) else 0,
                    stress_dd=a.drawdown.min(),stress_missed=len(missed))
        c["stress"]=a.pnl
        c.to_parquet(folder/(k+"_5m.parquet"),index=False)
        daily=b.ledger.daily(c)
        frame=pd.DataFrame(dict(date=date(np.arange(*WINS[tag],DAY)),net=daily,stress=b.ledger.daily(c,"stress"),
                                btc_net=b.ledger.daily(c,"btc_net")))
        frame.to_csv(folder/(k+"_daily.csv"),index=False)
        if tag=="valid":
            at=(tick("2025-10-01")-WINS[tag][0])//DAY
            q3,q4=daily[:at].sum(),daily[at:].sum()
            row.update(q3=q3,q4=q4,pass_valid=bool(min(q3,q4,row["ret"],row["stress"])>0 and len(z)>=40 and row["coins"]>=15))
    return row,z,c
