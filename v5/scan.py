"""One-sided pre-break alerts plus the V4 positive-stage comparator."""
from context import *
from extend import patched
from stages import lag,high,low,total,spaced,feature_rows
from concurrent.futures import ThreadPoolExecutor


def scout(a,btc):
    c,h,l,q=[a[:,k].astype(float) for k in [C,H,L,Q]]
    ix=np.arange(len(c))
    buy=a[:,B].astype(float)
    lastfee=np.maximum.accumulate(np.where(np.isfinite(a[:,RATE]),ix,-99999))
    base=btc[:,C].astype(float)
    hi=high(h,DAY)
    lo=low(l,DAY)
    ok=(ix>=DAY)&(total(np.isfinite(c)&(c>0)&(l>0)&np.isfinite(h),DAY+1)==DAY+1)
    ok&=(ix-lastfee<=108)&(low(q,12)>0)&(total(q,12)>=1.e6)&(q>=5.e4)
    # Include incipient moves, filter sideways low activity before using a future outcome.
    diff=c/lag(c,3)-base/lag(base,3)
    r=c/lag(c,3)-1
    q3=total(q,3)
    accel=q3/np.maximum(25000,(total(q,75)-q3)/24.)
    imbalance=2*total(buy,3)/np.maximum(q3,1)-1
    position=c/lag(high(h,36))-1
    ok&=total(np.isfinite(buy),3)==3
    ok&=(hi/lo>=1.06)&(position>=-.04)&(position<=.015)
    ok&=(c/lag(c,6)<1.035)&(c/lag(c,12)<1.075)
    burst=ok&(r>=.012)&(diff>=.012)&(accel>=2.5)&(imbalance>.06)
    pressure=ok&(r>=-.004)&(r<.012)&(accel>=3.5)&(imbalance>=.18)&(c/hi>=.90)
    eligible=np.flatnonzero(burst|pressure)
    if len(eligible):
        eligible=eligible[np.partition(q[eligible[:,None]-np.arange(12)],2,axis=1)[:,2]>=1e4]
    picked=spaced(eligible,48)
    if not len(picked):
        return []
    old=np.maximum.accumulate(np.where(burst|pressure,ix,-99999))
    run=high(c/lo-1,DAY)
    return [(i,k,old[i-1],lastfee[i],run[i]) for k,mask in [(3,burst),(4,pressure)]
             if len(i:=picked[mask[picked]])]


def build_one(item):
    src,sym=item
    a=patched(src,sym)
    btc=bars(src,"BTCUSDT")
    active=np.flatnonzero(a[:,Q]>0)
    if len(active)<12:
        return None
    lo=max(0,active[0]-DAY)
    hi=active[-1]+1
    a,btc=a[lo:hi],btc[lo:hi]
    if len(a)<DAY+1:
        return None
    with np.errstate(divide='ignore',invalid='ignore'):
        chosen=scout(a,btc)
        if not chosen:
            return None
        z=feature_rows(a,btc,chosen,START[src]+lo,sym)
    return z


def build():
    frames=[]
    for src in ("history","recent"):
        # Stage 0/1/2 triggers are identical to V4, all with causal features.
        parent=pd.read_parquet(V4/"data"/(src+"_events.parquet"))
        frames.append(parent[parent.stage<=2].copy())
        syms=[k for k in names(src) if k not in EXCLUDE and k not in ("BTCUSDT","ETHUSDT")]
        with ThreadPoolExecutor(3) as pool:
            for n,x in enumerate(pool.map(build_one,[(src,s) for s in syms])):
                if x is not None:
                    frames.append(x)
                if n%100==0:
                    print(src,n,flush=True)
    events=pd.concat(frames,ignore_index=True)
    events=events[(events.sym!=CASE)|(events.t>=WINS["case"][0])]
    events=events.sort_values(["t","sym","stage"]).drop_duplicates(["t","sym"]).reset_index(drop=True)
    # Stage 3-4 use time since last precursor, 0-2 use time since last V4 breakout.
    for k in range(5):
        events["stage_"+str(k)]=(events.stage==k).astype("float32")
    assert np.isfinite(events[["px","vol288","depth","amount"]]).all().all()
    assert not np.isinf(events.drop(columns="sym").values).any()
    events[["sym","t","stage"]].to_parquet(HOME/"events.new",index=False)
    (HOME/"events.new").replace(HOME/"events.parquet")
    events.to_parquet(HOME/"features.parquet",index=False)
    days=events.assign(day=events.t//DAY).drop_duplicates(["sym","day"])
    days=days[['sym','day']].copy()
    days['sample']=submask(days.assign(t=days.day*DAY))
    days['date']=date(days.day*DAY)
    days.to_csv(HOME/"days.csv",index=False)
    print("Events",len(events),"days",len(days),"sample",int(days['sample'].sum()))
    print(pd.crosstab(date(events.t).year,events.stage))
    print(pd.crosstab(days.date.dt.year,days['sample']))

if __name__=="__main__":
    build()
