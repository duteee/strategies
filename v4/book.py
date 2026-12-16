"""Order-reservation and 5m mark-to-market ledger. Each side follows its own exit policy."""
from unittest.mock import patch
from base import *
from targets import GUARD,HOLD,DECISIONS,state
from learn import impute,NAMES,META,lgb

CASH=ledger.CASH
SLOTS=ledger.SLOTS
TRAIL=.12
ARM=.20


def plan(x,k,tag):
    left,right=WINS[tag]
    mask=x[k].ne(0)&np.isfinite(x[k])
    orders=x.loc[mask,META+["fold"]].copy()
    orders["side"]=np.sign(x.loc[mask,k]).astype("int8")
    orders["priority"]=x.loc[mask,k].abs()
    orders=orders.sort_values(["t","priority","sym"],ascending=[True,False,True]).reset_index(drop=True)
    # Absolute ticks before 2024-07-01 are negative. Reservation works on a local nonnegative clock.
    orders["t"]-=left
    assert orders.t.ge(0).all()
    z,skip=ledger.plan(orders,(0,right-left),HOLD)
    z["t"]+=left
    assert z.groupby("sym").t.diff().dropna().ge(HOLD+3).all()
    return z,dict(signals=len(orders),planned=len(z),**skip)


def barrier(closes,entry,side,lag,trailing=False):
    """On first crossing (at a close) wait through the next bar(s) before exit."""
    path=side[:,None]*(closes/entry[:,None]-1.)
    hit=path<=-GUARD
    if trailing:
        best=np.maximum.accumulate(path,axis=1)
        hit|=(best>=ARM)&(path<=best-TRAIL*(1+best))
    j=np.where(hit.any(axis=1),hit.argmax(axis=1)+lag,HOLD)
    return np.minimum(j,HOLD)


def choose_life(orders,tag,kind,shock=False,flip=False):
    lag=2+int(shock)
    p=orders.copy().reset_index(drop=True)
    if flip:
        p["side"]*=-1
    p["i"]=p.t+lag-start(tag)
    life=np.full(len(p),HOLD,dtype=int)
    for s,loc in p.groupby("sym",observed=True).indices.items():
        a=bars(panel(tag),s)
        i=p.i.values[loc]
        entry=a[i,VW].astype(float)
        side=p.side.values[loc]
        history=a[i[:,None]+np.arange(HOLD),C].astype(float)
        life[loc]=barrier(history,entry,side,lag,kind=="K")
    if kind!="L":
        return life
    # Q decisions on signal time +3/6/12h, entering and closing at matching delayed VWAPs.
    forecast=np.full(len(p),HOLD,dtype=int)
    for fold,indices in p.groupby("fold",observed=True).indices.items():
        folder=MODELS/fold
        z=p.iloc[indices]
        for h in DECISIONS:
            ids=[]
            feats=[]
            for s,loc in z.groupby("sym",observed=True).indices.items():
                rows=indices[loc]
                # No information after h affects whether the position is still live at h.
                rows=rows[(life[rows]>h)&(forecast[rows]>h)]
                if len(rows):
                    a=bars(panel(tag),s)
                    i=p.i.values[rows]
                    d=i+h-lag
                    for side in (1,-1):
                        use=p.side.values[rows]==side
                        if use.any():
                            ids.append(rows[use])
                            feats.append(state(a,i[use],d[use],side))
            if not ids:
                continue
            j=np.concatenate(ids)
            x=np.concatenate(feats)
            med=np.load(folder/f"exit_{h}_fill.npy")
            net=lgb.Booster(model_file=str(folder/f"exit_{h}.txt")).predict(impute(x,med),num_threads=4)
            forecast[j[net<=0]]=h
    return np.minimum(life,forecast)


def replay(z,tag,kind,shock=False):
    p=panel(tag)
    origin=start(p)
    l,r=WINS[tag]
    lag=2+int(shock)
    life=choose_life(z,tag,kind,shock)
    reverse=choose_life(z,tag,kind,shock,True) if not shock else None
    btc=bars(p,"BTCUSDT")
    change,rel,slots,usd=np.zeros((4,r-l))
    misses=[]
    result=[]
    # V2's symmetric take-profit is disabled only during this dedicated V4 replay.
    with patch.object(ledger,"BAND",np.inf):
        for sym,sub in z.groupby("sym",observed=True,sort=False):
            assert (sym==CASE)==(tag=="case")
            a=bars(p,sym)
            for x in sub.itertuples():
                ix=x.Index
                enter=x.t+lag
                i=enter-origin
                end=int(life[ix])
                val=ledger.trade(a,btc,i,end,x.qty,x.side,shock)
                if val is None:
                    misses.append((sym,x.t))
                    continue
                rec,d,b=val
                assert len(d)==end+1 and l<=enter<enter+end<r
                piece=slice(enter-l,enter+end-l+1)
                change[piece]+=d
                rel[piece]+=b
                slots[piece]+=1
                usd[piece]+=rec["nominal"]
                if not shock:
                    h=int(reverse[ix])
                    if h!=end:
                        other=ledger.trade(a,btc,i,h,x.qty,-x.side,False)[0]
                        rec["opposite"]=other["pnl"]
                    rec["reverse_exit"]=enter+h
                else:
                    rec.pop("opposite",None)
                rec.update(sym=sym,t=x.t,enter=enter,leave=enter+end,side=x.side,qty=x.qty,stage=x.stage,
                           early=bool(end<HOLD),decision=x.px,fold=x.fold,priority=x.priority)
                result.append(rec)
    assert slots.max()<=SLOTS and len(result)+len(misses)==len(z)
    trades=pd.DataFrame(result)
    if len(trades):
        trades=trades.sort_values(["enter","sym"]).reset_index(drop=True)
        assert (trades.groupby("sym").leave.shift().fillna(l-1)<trades.enter).all()
        trades["signal_utc"]=date(trades.t+1)
        trades["entry_start_utc"]=date(trades.enter)
        trades["exit_start_utc"]=date(trades.leave)
        np.testing.assert_allclose([trades.pnl.sum(),trades.btc_net.sum()],[change.sum(),rel.sum()],atol=1e-6)
    nav=CASH+change.cumsum()
    equity=pd.DataFrame(dict(utc=date(np.arange(l+1,r+1)),pnl=change,btc_net=rel,equity=nav,
                          open_orders=slots.astype("int16"),nominal=usd,
                          drawdown=nav/np.maximum.accumulate(np.maximum(CASH,nav))-1.))
    return trades,equity,misses


def run(x,k,tag,root):
    folder=root/tag
    folder.mkdir(exist_ok=True,parents=True)
    orders,audit=plan(x,k,tag)
    z,c,errors=replay(orders,tag,k)
    failed=set(errors)
    orders["missed"]=[(s,t) in failed for s,t in zip(orders.sym,orders.t)]
    assert orders.missed.sum()==len(errors)
    summary=ledger.describe(z,c,errors)
    summary.update(audit,key=k,tag=tag,longs=int(z.side.gt(0).sum()) if len(z) else 0,
                   held=float((z.leave-z.enter).mean()*5) if len(z) else 0.,
                   penalty=z.penalty.sum()/CASH if len(z) else 0.,avg_exposure=float(c.nominal.mean()/CASH))
    if tag not in ("qlib","case"):
        summary.update(worst_min=np.nan,lost_mark=np.nan)
    orders.to_parquet(folder/f"{k}_orders.parquet",index=False)
    z.to_parquet(folder/f"{k}_trades.parquet",index=False)
    if tag not in ("qlib","early"):
        st,cs,err=replay(orders,tag,k,True)
        summary.update(stress=cs.pnl.sum()/CASH,stress_over=int(st.share.gt(1).sum()) if len(st) else 0,
                       stress_missed=len(err),stress_dd=cs.drawdown.min())
        st.to_parquet(folder/f"{k}_stress.parquet",index=False)
        c["stress"]=cs.pnl
        c.to_parquet(folder/f"{k}_5m.parquet",index=False)
        days=ledger.daily(c)
        daily=pd.DataFrame(dict(date=date(np.arange(*WINS[tag],DAY)),net=days,stress=ledger.daily(c,"stress"),
                                btc_net=ledger.daily(c,"btc_net")))
        daily.to_csv(folder/f"{k}_daily.csv",index=False)
        if tag=="valid":
            split=(tick("2025-10-01")-WINS[tag][0])//DAY
            q3,q4=days[:split].sum(),days[split:].sum()
            summary.update(q3=q3,q4=q4,pass_valid=bool(min(q3,q4,summary["ret"],summary["stress"])>0
                           and len(z)>=40 and summary["coins"]>=15))
    return summary,z,c
