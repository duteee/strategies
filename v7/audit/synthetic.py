"""Synthetic checks only. No model output, real labels or account files are read."""
import sys,json
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import ledger7, train7, labels7
from base7 import np,pd,C,H,L,O,VW,RATE,MARK,Q,N,B,DAY,WINS,b
from scan7 import snapshot
from proxy7 import features

def prefix():
    rng=np.random.default_rng(42)
    n=1441
    a=np.full((n,11),np.nan)
    price=np.exp(np.cumsum(rng.standard_normal(n)*.011))
    a[:,C]=a[:,VW]=price
    a[:,O]=np.r_[price[0],price[:-1]]
    a[:,H]=np.maximum(a[:,O],price)*1.003
    a[:,L]=np.minimum(a[:,O],price)*.997
    a[:,Q]=1e6
    a[rng.choice(n,93),Q]*=7
    a[:,B]=a[:,Q]*.53
    a[:,N]=100
    a[::48,RATE]=rng.normal(0,.0005,len(a[::48]))
    a[:,MARK]=price
    btc=a.copy()
    btc[:,C]=50000+np.arange(n)
    prem=rng.normal(0,.004,n)
    s=snapshot(a,btc,0,"ABCUSDT").sort_values("t").reset_index(drop=True)
    base=features(prem,s.t.to_numpy(),s)
    flags=s.filter(regex='^stage_').sum().astype(int)
    assert len(flags)==6 and flags.gt(0).all()
    for j,t in enumerate(s.t):
        cut=a[:t+1].copy()
        cut[t,RATE]=.1
        ctrl=snapshot(cut,btc[:t+1],0,"ABCUSDT").sort_values('t').reset_index(drop=True)
        pd.testing.assert_frame_equal(s.iloc[:j+1],ctrl,check_exact=True)
        x=features(prem[:t],ctrl.t.to_numpy(),ctrl)
        np.testing.assert_array_equal(x,base[:j+1])
    return dict(bars=n,events=len(s),flags=flags.to_dict(),scan_fields=len(s.columns),premium_fields=base.shape[1])

def new_targets():
    lab=np.full((500,11),np.nan)
    lab[:,Q]=2.e6
    lab[:,C]=lab[:,VW]=lab[:,MARK]=100.
    lab[302,RATE]=0
    cols=[s+'_'+k for s in ('L','S') for k in labels7.Y]
    cases=[]
    for side,orientation in (('L',1),('S',-1)):
        for gross in (0.,.149):
            lab[332,RATE]=-.005*orientation
            lab[374,VW]=100.*(1+orientation*gross)
            raw=labels7.outcome(lab,np.array([300]),72)
            y=pd.DataFrame(raw,columns=cols)
            actual={key:float(train7.objective(y,side,key)[0]) for key in ("tail","hit","debit")}
            assert actual["tail"]==0.
            assert actual["hit"]==int(gross>0.)
            np.testing.assert_allclose(actual["debit"],gross-.001*(2.+orientation*gross))
            assert y[side+"_"+("hit" if gross==0 else "tail")].iat[0]==1.
            cases.append(dict(side=side,gross=gross,**actual))
    return cases

def scalar(asset,t,h,sign,wait,lag,notices,shock):
    ent=t+lag+wait
    p=float(asset[ent,VW])
    leave=t+h+lag
    reason='horizon'
    # Iterate clock times; no bar at or after the current exit can affect the decision.
    for j in range(t+1,leave):
        if j>=leave:
            break
        if j in notices[sign] and ent<j+4+shock<leave:
            leave=j+4+shock
            reason='fee'
        if j>=ent and sign*(asset[j,C]/p-1)<=-.15 and j+lag<leave:
            leave=j+lag
            reason='price'
    o=float(asset[leave,VW])
    fund=-sign*np.nansum(asset[ent+1:leave+1,RATE]*asset[ent+1:leave+1,MARK])
    profit=(o-p)*sign+fund-(.001+.001*shock)*(o+p)
    return ent,leave,reason,profit,fund

def cash():
    rng=np.random.default_rng(894747)
    n=3200
    a=np.full((n,11),np.nan)
    a[:,Q]=2.e6
    a[:,C]=20.*np.exp(np.cumsum(rng.normal(0,.013,n)))
    a[:,VW]=a[:,C]*np.exp(rng.normal(0,.003,n))
    a[:,MARK]=a[:,C]*.998
    a[::48,RATE]=rng.normal(0,.0018,len(a[::48]))
    btc=a.copy()
    btc[:,C]=btc[:,VW]=20000*np.exp(np.cumsum(rng.normal(0,.001,n)))
    counts=np.zeros(5,dtype=int)
    fixed={"Drift":576,"WaitS":72,"WaitL":72,"CrossS":72,"CrossL":72,"After":72}
    def fake(src,s):
        return btc if s=="BTCUSDT" else a
    # Both signs are deliberately exercised for each branch, even for one-way strategies.
    for k in ('HotClock','WaitS','WaitL','CrossS','CrossL','FadeClock','Both','Drift','After'):
        for orient in (1,-1):
            h=fixed.get(k,288)
            assert h==ledger7.horizon(k)
            ticks=np.arange(38,n-h-5,h+5)
            for sh in (False,True):
                lenq=len(ticks)
                eta=rng.integers(1,9,lenq).astype(float)
                if k.startswith(('Wait','Cross')):
                    eta[:]=6
                pred=rng.choice([-.0005,.0005,-.0007,.0007,np.nan],size=lenq)
                q=pd.DataFrame(dict(sym='AUDITUSDT',t=ticks,side=orient,qty=1.,stage=0,
                        px=20.,priority=.023,fold='unit',eta=eta,pred=pred))
                gated=k in ("HotClock","StartClock","FadeClock","Both")
                notes={i:set(np.arange(42+(i+1)*12,n,96).tolist()) if gated else set() for i in (1,-1)}
                rec={('AUDITUSDT',i):np.array(sorted(when),int) for i,when in notes.items()}
                with patch.dict(WINS,{"unit":(0,n)}),patch.object(ledger7,'notices',return_value=rec),patch.object(ledger7,'bars',fake):
                    z,curve,miss=ledger7.replay(q,k,'unit',sh)
                assert len(z)==len(ticks) and not miss
                for m,r in enumerate(z.itertuples(index=False)):
                    wait=0
                    if k in ('WaitS','WaitL'):
                        wait=5
                    elif gated and 3<=eta[m]<=6 and orient*pred[m]>=.0005:
                        wait=int(eta[m])-1
                    ent,end,reason,pnl,fund=scalar(a,ticks[m],h,orient,wait,2+int(sh),notes,sh)
                    assert (r.enter,r.leave,r.wait)==(ent,end,wait)
                    np.testing.assert_allclose([r.pnl,r.funding],[pnl,fund],atol=1.e-10,rtol=1.e-11)
                    assert (r.fee_exit,r.price_exit)==(reason=='fee',reason=='price')
                    counts+=np.array([1,wait>0,r.fee_exit,r.price_exit,0],int)
                    if not sh:
                        alt,exit2,_,op,_=scalar(a,ticks[m],h,-orient,wait,2,notes,False)
                        assert alt==ent and exit2==r.reverse_exit
                        np.testing.assert_allclose(op,r.opposite,atol=1.e-10,rtol=1.e-11)
                        counts[4]+=1
                np.testing.assert_allclose(curve.pnl.sum(),z.pnl.sum(),atol=1.e-9)
                assert curve.open_orders.sum()==(z.leave-z.enter+1).sum()
                assert (curve.open_orders<=10).all()
    return dict(zip(("orders","deferred","fee_exit","price_exit","checked_reverse"),counts.tolist()))


def queues():
    # Negative absolute timestamps are legal in the early challenge.
    origin=-500
    symbols=["AAAUSDT","AAAUSDT"]+[f"S{i}USDT" for i in range(10)]+["LASTUSDT"]
    times=np.array([0,1]+[2]*10+[1000-72-3],int)+origin
    signal=np.r_[1,-1,[-1,1]*5,-1]
    raw=pd.DataFrame(dict(sym=symbols,t=times,stage=2,px=20.,vol288=.1,amount=2.e6,
                depth=1.e5,fold="synthetic",eta=6,pred=-.0006,ready=1,CrossS=signal))
    with patch.dict(WINS,{"unit":(origin,origin+1000)}):
        orders,d=ledger7.plan(raw,"CrossS","unit")
        assert d["boundary"]==1 and d["reserved"]==1 and d["slots"]==1
        assert len(orders)==10 and orders.sym.nunique()==10
        assert orders.t.min()==origin and orders.side.nunique()==2
        assert (orders.qty*orders.px<=500.).all()
        wait=raw.copy()
        wait["WaitS"]=raw.CrossS
        other,_=ledger7.plan(wait,"WaitS","unit")
        pd.testing.assert_frame_equal(orders,other,check_exact=True)
    return {k:int(v) for k,v in d.items()}

def extreme_loss():
    # A synthetic gap against a short, a settled fee at the exact exit and an unrelated
    # positive rate at the exact entry. Only the latter is outside the accounting period.
    a=np.full((400,11),np.nan)
    a[:,C]=a[:,MARK]=a[:,VW]=100.
    a[:,Q]=1.e6
    a[102,RATE]=.08
    a[106,RATE]=-.003
    a[104,C]=120.
    a[106,VW]=230.
    btc=a.copy()
    btc[:,C]=btc[:,VW]=20000.
    q=pd.DataFrame(dict(t=[100],sym="AUDITUSDT",side=-1,eta=4.,pred=.004,fold="s",px=100.,
                        stage=1,priority=.2,qty=1.))
    with patch.dict(WINS,{"unit":(0,len(a))}),patch.object(ledger7,"bars",lambda src,s: btc if s=="BTCUSDT" else a):
        z,curve,_=ledger7.replay(q,"CrossS","unit")
        r=z.iloc[0]
        assert r.enter==102 and r.leave==106
        np.testing.assert_allclose(r.funding,-.3)
        np.testing.assert_allclose(r.pnl,-130.-.3-.33)
        assert r.pnl < -r.nominal
    return {"short_gap_loss":float(r.pnl),"nominal":float(r.nominal),"carry":float(r.funding)}

if __name__=="__main__":
    summary=dict(prefix=prefix(),label_examples=new_targets(),cash=cash(),limits=queues(),gap=extreme_loss())
    result=json.dumps(summary,ensure_ascii=False,indent=2)
    (HERE/"synthetic.json").write_text(result+"\n",encoding="utf8",newline="\n")
    print(result)
