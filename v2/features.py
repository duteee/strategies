"""All features are measured no later than the signal close. No forward target in these files."""
import sys
import numpy as np
import pandas as pd
from data import DATA, PANELS, DAY, O,H,L,C,Q,VW,RATE,CASE, date, bars,names,start,sha

FEATURES = ("r1 r3 r12 r48 r144 r288 rel12 rel48 rel288 trend residual beta vol48 vol288 "
            "span4 span24 draw up run wick body clv vr surge impact depth hour_amt vwap_gap "
            "peak_age rate rate_age phase_sin phase_cos").split()


def linear(hist):
    # 24 hourly log-closes, oldest to most recent. Target one hour past the final observation.
    x=np.arange(24,dtype=float)-11.5
    slope=(hist@x)/(x@x)
    return slope*24,hist.mean(axis=1)+12.5*slope


def rolling(a,n,kind):
    return getattr(pd.Series(a).rolling(n),kind)().to_numpy()


def features(a, btc, offset, lo, hi):
    c,h,l,q=map(lambda j:np.asarray(a[:,j],float),[C,H,L,Q])
    n=len(c)
    assert len(btc)==n
    low=rolling(l,DAY,"min")
    high=rolling(h,DAY,"max")
    run=pd.Series(c/low-1).rolling(DAY,min_periods=1).max().to_numpy()
    swing=high/low-1
    high4,low4=rolling(h,48,"max"),rolling(l,48,"min")
    span4=high4/low4-1
    hr=rolling(q,12,"sum")
    now=np.arange(n)+offset
    cond=((swing>=.20)&(span4>=.05)&(run>=.15)&(q>=5e4)&(hr>=1e6)
          &(rolling(q,12,"min")>0)&(now>=lo)&(now<hi)&(np.arange(n)>=DAY))
    t=np.flatnonzero(cond)
    if not len(t):
        return pd.DataFrame()
    f={"t":now[t],"run":run[t],"span4":span4[t],"span24":swing[t],"hour_amt":hr[t],
       "px":c[t],"amount":q[t],"draw":c[t]/high[t]-1,"up":c[t]/low[t]-1}
    for j in (1,3,12,48,144,288):
        f["r"+str(j)]=c[t]/c[t-j]-1
    hist=t[:,None]-np.arange(288,0,-12)
    log=np.log(c[hist])
    b=np.asarray(btc[:,C],float)
    market=np.log(b[hist])
    f["trend"],projected=linear(log)
    f["residual"]=np.log(c[t])-projected
    dx=np.diff(market,axis=1)
    dx-=dx.mean(axis=1,keepdims=True)
    # Shrink noisy slopes towards one using 0.5% hourly prior scale.
    f["beta"]=np.clip(((dx*np.diff(log,axis=1)).sum(1)+.0006)/((dx*dx).sum(1)+.0006),0,3)
    for j in (12,48,288):
        f["rel"+str(j)]=f["r"+str(j)]-f["beta"]*(b[t]/b[t-j]-1)
    for j in (48,288):
        f["vol"+str(j)]=rolling(np.diff(np.log(c),prepend=np.nan),j,"std")[t]*np.sqrt(j)
    f["wick"]=(h[t]-np.maximum(a[t,O],c[t]))/c[t]
    f["body"]=c[t]/a[t,O]-1
    f["clv"]=(c[t]-low4[t])/(high4[t]-low4[t])
    dayq=rolling(q,288,"sum")[t]
    f["vr"]=hr[t]/np.maximum((dayq-hr[t])/23,1e5)
    f["surge"]=q[t]/np.maximum((hr[t]-q[t])/11,1e4)
    f["impact"]=f["r12"]/np.maximum(f["vol48"],.002)
    prev12=q[t[:,None]-np.arange(12)]
    f["depth"]=np.sort(prev12,axis=1)[:,2]
    f["vwap_gap"]=c[t]/(rolling(c*q,288,"sum")[t]/dayq)-1
    age=np.zeros(len(t))
    for i in range(0,len(t),500):
        ix=t[i:i+500,None]-np.arange(288)
        age[i:i+500]=np.argmax(h[ix],axis=1)
    f["peak_age"]=age
    rates=np.flatnonzero(np.isfinite(a[:,RATE]))
    if not len(rates):
        return pd.DataFrame()
    k=np.searchsorted(rates,t,side="right")-1
    f["rate"]=a[rates[k],RATE]
    f["rate_age"]=np.where(k>=0,t-rates[k],np.inf)
    f["phase_sin"]=np.sin((now[t]+1)*2*np.pi/96)
    f["phase_cos"]=np.cos((now[t]+1)*2*np.pi/96)
    df=pd.DataFrame(f)
    # Need at least one historical settlement at most 9 hours old.
    df=df.loc[(df.rate_age<=108)&(df.depth>=1e4)].dropna()
    assert np.isfinite(df.to_numpy()).all()
    return df.astype({key:"float32" for key in df.columns if key!="t"})


def build(tag):
    btc=bars(tag,"BTCUSDT")
    s0=start(tag)
    left,right=PANELS[tag]
    chunks=[]
    quality=pd.read_csv(DATA/tag/"quality.csv").set_index("sym")
    for n,s in enumerate(quality.index):
        assert sha(DATA/tag/(s+".npy"))==quality.loc[s,"sha256"]
        if s in ("BTCUSDT","ETHUSDT"):
            continue
        a=bars(tag,s)
        x=features(a,btc,s0,left,right)
        if len(x):
            x["sym"]=s
            if s==CASE:
                x.to_parquet(DATA/tag/"case.parquet",index=False)
            else:
                chunks.append(x)
        if n%100==0:
            print(tag,n,len(quality),flush=True)
    z=pd.concat(chunks,ignore_index=True)
    z["sym"]=z.sym.astype("category")
    z=z.sort_values(["t","sym"]).reset_index(drop=True)
    assert not z.duplicated(["t","sym"]).any() and CASE not in set(z.sym)
    z.to_parquet(DATA/tag/"events.parquet",index=False)
    print(tag,len(z),z.sym.nunique(),flush=True)


if __name__=="__main__":
    for arg in sys.argv[1:]:
        build(arg)
