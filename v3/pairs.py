"""Explicitly exploratory ranking study, kept outside the main model and evaluation locks."""
from common import *
from run_experiment import DESIGN,DEVELOP,EVALUATION
from friction import adjust

FOLDER=OUT/"diagnostics"/"pairs"
KEYS=["rel12","crowd_gap","P","T","I","X","R","N","Q"]


def hourly(tag):
    panel=history.panel(tag)
    b=pd.read_parquet(STORE/f"{panel}_base.parquet",columns=["sym","t","rel12"])
    f=pd.read_parquet(STORE/f"{panel}_interest.parquet",columns=["crowd_gap"])
    s=pd.read_parquet(OUT/(panel+"_scores.parquet"),columns=["sym","t","vol288","px","amount","depth"]+KEYS[2:])
    assert len(s)==len(f) and np.array_equal(s.t,b.t) and np.array_equal(s.sym,b.sym)
    s["rel12"]=b.rel12
    s["crowd_gap"]=f.crowd_gap
    a,c=WINS[tag]
    ok=(s.t+1)%12==0
    ok&=s.t.ge(a)&(s.t+HOLD+3<c)
    x=s.loc[ok].dropna(subset=KEYS).copy()
    x["limit"]=np.minimum.reduce([np.full(len(x),500.),45/np.maximum(x.vol288.values,.06),
                        .005*x.amount.values,.005*x.depth.values])
    assert not x.sym.eq(CASE).any() and not x.duplicated(["t","sym"]).any()
    return x.loc[x.groupby("t").t.transform("size")>=4].reset_index(drop=True)


def plan(x,key):
    f=x.sort_values(["t",key,"sym"],ascending=[True,False,True]).reset_index(drop=True)
    score=f[key].to_numpy()
    edges=np.flatnonzero(np.diff(f.t.to_numpy(),prepend=-1))
    ends=np.r_[edges[1:]-1,len(f)-1]
    tick,assets,limit,price=[f[k].to_numpy() for k in ("t","sym","limit","px")]
    blocked={}
    chosen=[]
    for i,j in zip(edges,ends):
        t=tick[i]
        assert j-i>=3 and t==tick[j]
        if score[i]==score[i+1] or score[j]==score[j-1]:
            continue
        a,b=assets[i],assets[j]
        if max(blocked.get(a,-1),blocked.get(b,-1))>t:
            continue
        ticket=min(limit[i],limit[j])
        if ticket<25:
            continue
        q0,q1=(np.floor(ticket/price[k]*1e6)/1e6 for k in (i,j))
        if min(q0,q1)<=0:
            continue
        blocked[a]=blocked[b]=t+HOLD+3
        chosen.extend([(a,t,1,q0,price[i],ticket),(b,t,-1,q1,price[j],ticket)])
    z=pd.DataFrame(chosen,columns=["sym","t","side","qty","px","ticket"])
    assert not z.empty and (z.groupby("t").side.sum()==0).all()
    assert not z.duplicated(["sym","t"]).any()
    assert z.groupby("sym").t.diff().dropna().gt(HOLD).all()
    return z


def randomizations(trades,curve):
    # A paired coin flips both sides together, including pairs with a failed leg.
    y=(trades.pnl-trades.opposite)/(2*ledger.CASH)
    by_pair=y.groupby(trades.t).sum().to_numpy()
    by_week=y.groupby((trades.enter-WINS["test"][0])//(7*DAY)).sum().to_numpy()
    d=ledger.daily(curve)
    vectors=[by_pair,by_week,ledger.weeks(d),ledger.weeks(ledger.daily(curve,"btc_net")),
             trades.groupby("sym").pnl.sum().to_numpy()/ledger.CASH]
    pv=[inference.sign_p(x,SEED+90+i) for i,x in enumerate(vectors)]
    lo,hi=inference.circular_ci(d)
    return dict(pair_p=pv[0],week_side=pv[1],week_net=pv[2],week_btc=pv[3],asset=pv[4],
                raw=max(pv),lo=lo,hi=hi)


def run():
    assert digest(ROOT/"pairs.md")== (ROOT/"pairs.sha256").read_text().strip().lower()
    for lock in (DESIGN,DEVELOP,EVALUATION):
        verify(lock)
    results=[]
    for tag in ["valid","test","qlib"]:
        src=hourly(tag)
        dest=FOLDER/tag
        dest.mkdir(parents=True,exist_ok=True)
        for key in KEYS:
            o=plan(src,key)
            z,c,m=ledger.replay(tag,o,HOLD)
            h,b,e=ledger.replay(tag,o,HOLD,shock=True)
            daily=ledger.daily(c)
            r=ledger.describe(z,c,m)
            r.update(tag=tag,key=key,pairs=len(o)//2,pair_skew=int((z.groupby("t").size()!=2).sum()),
                     stress=ledger.daily(b).sum(),stress_miss=len(e),stress_worst=b.drawdown.min(),
                     pre_base=adjust(z,-.001),penalty=z.penalty.sum()/ledger.CASH)
            if tag=="test":
                r.update(randomizations(z,c))
                r.update(market.regress(daily,pd.read_csv(OUT/"market.csv",index_col=0,parse_dates=True)) | {"n":len(z)})
            if tag=="valid":
                split=(history.tick("2025-10-01")-WINS["valid"][0])//DAY
                r.update(q3=daily[:split].sum(),q4=daily[split:].sum())
            for name,table in [("orders",o),("trades",z),("stress",h)]:
                table.to_parquet(dest/(key+"_"+name+".parquet"),index=False)
            c["stress"]=b.pnl
            c.to_parquet(dest/(key+"_5m.parquet"),index=False)
            results.append(r)
            print(tag,key,len(z),r["ret"],r["stress"],flush=True)
    d=pd.DataFrame(results)
    mask=d.tag=="test"
    d.loc[mask,"holm"]=inference.holm(d.loc[mask,"raw"])
    d["eligible"]=False
    d.to_csv(FOLDER/"exploratory.csv",index=False)


if __name__=="__main__":
    run()
