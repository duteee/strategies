"""Four causal high-activity stages, evaluated on every closed 5-minute bar."""
from concurrent.futures import ThreadPoolExecutor
from base import *
from scipy.ndimage import maximum_filter1d,minimum_filter1d

STAGES=["first","repeat","reclaim","breakdown"]
META=["sym","t","stage","px","amount","depth","vol288"]
REFRACTORY=48


def lag(a,k=1):
    return np.r_[np.full(k,np.nan),a[:-k]]


def high(a,n):
    out=maximum_filter1d(np.where(np.isfinite(a),a,-np.inf),n,origin=(n-1)//2,mode="constant",cval=-np.inf)
    out[:n-1]=np.nan
    out[~np.isfinite(out)]=np.nan
    return out


def low(a,n):
    return -high(-a,n)


def total(a,n):
    x=np.cumsum(np.r_[0.,np.nan_to_num(a.astype(float))])
    return np.r_[np.full(n-1,np.nan),x[n:]-x[:-n]]


def spaced(indices,w=REFRACTORY):
    out=[]
    i=0
    while i<len(indices):
        t=indices[i]
        out.append(t)
        i=indices.searchsorted(t+w)
    return np.asarray(out,dtype="int64")


def detect(a,btc):
    n=len(a)
    if n<DAY+1:
        return []
    c,h,l,q=[a[:,i].astype(float) for i in (C,H,L,Q)]
    ix=np.arange(n)
    # Require 24h of observed prices and a valid recent volume/fee history.
    h24=high(h,DAY)
    l24=low(l,DAY)
    swing=h24/l24-1
    hour=total(q,12)
    rate_ix=np.maximum.accumulate(np.where(np.isfinite(a[:,RATE]),ix,-99999))
    trades=low(q,12)>0
    trades&=total(np.isfinite(c)&(c>0)&(l>0)&np.isfinite(h),DAY+1)==DAY+1
    ok=(ix>=DAY)&(swing>=.10)&(hour>=1.e6)&(q>=5.e4)&trades&(ix-rate_ix<=108)
    # A quick minimum-depth gate. Empty intervals cannot trigger.
    rows=np.flatnonzero(ok)
    for j in range(0,len(rows),8192):
        t=rows[j:j+8192]
        ok[t]&=np.partition(q[t[:,None]-np.arange(12)],2,axis=1)[:,2]>=1e4
    r3=c/lag(c,3)-1
    r6=c/lag(c,6)-1
    r12=c/lag(c,12)-1
    b=btc[:,C].astype(float)
    rel=r12-(b/lag(b,12)-1)
    burst=total(q,6)/np.maximum((total(q,78)-total(q,6))/12,5.e4)
    peak=c>lag(high(h,36))*1.001
    launch=ok&peak&(r6>=.035)&(rel>=.03)&(burst>=1.6)
    previous=np.maximum.accumulate(np.where(launch,ix,-99999))
    last=np.r_[-99999,previous[:-1]]
    fresh=ix-last>DAY
    # Reversal and re-acceleration after a significant completed upward move.
    advance=high(c/l24-1,DAY)
    pull=c/h24-1
    base=ok&(advance>=.18)&(pull<=-.045)&(pull>=-.35)
    reclaim=base&~launch&(r3>=.018)&(c>lag(high(h,6)))
    failure=base&~launch&(r6<=-.025)&(c<lag(low(l,6)))
    selected=[]
    for stage,flag in enumerate([launch&fresh,launch&~fresh,reclaim,failure]):
        t=spaced(np.flatnonzero(flag))
        if len(t):
            selected.append((t,stage,last[t],rate_ix[t],advance[t]))
    return selected


def feature_rows(a,b,chosen,offset,sym):
    t=np.concatenate([g[0] for g in chosen])
    stage=np.concatenate([np.full(len(g[0]),g[1],dtype='int8') for g in chosen])
    prior,fees,run=(np.concatenate([g[i] for g in chosen]) for i in (2,3,4))
    s=pd.DataFrame(dict(t=t+offset,sym=sym,stage=stage))
    assert not s.t.duplicated().any() and (t>=DAY).all()
    c0,h0,l0,q0=[a[:,k].astype(float) for k in (C,H,L,Q)]
    close=c0[t]
    b0=b[:,C].astype(float)
    f=dict(px=close,amount=q0[t],run=run,age_launch=np.clip(t-prior,0,2*DAY),
           body=close/a[t,O]-1,wick=(h0[t]-np.maximum(a[t,O],close))/close,
           last_rate=a[fees,RATE],fee_age=t-fees)
    for k in range(4):
        f["stage_"+str(k)]=stage==k
    hist=t[:,None]-np.arange(DAY,0,-12)
    log=np.log(c0[hist])
    base=np.log(b0[hist])
    x=np.arange(24)-11.5
    slope=(log@x)/(x@x)
    f["trend"]=24*slope
    f["resid"]=np.log(close)-(log.mean(axis=1)+12.5*slope)
    f["detrended_r1h"]=np.log(close)-log[:,-1]-slope
    bx=np.diff(base,axis=1)
    bx-=bx.mean(axis=1,keepdims=True)
    f["beta"]=np.clip(((bx*np.diff(log,axis=1)).sum(1)+.0006)/((bx**2).sum(1)+.0006),0,3)
    for k in (1,3,6,12,36,72,144,288):
        f["r"+str(k)]=close/c0[t-k]-1
        if k in (6,12,72,288):
            m=b0[t]/b0[t-k]-1
            f["mkt"+str(k)]=m
            f["ex"+str(k)]=f["r"+str(k)]-f["beta"]*m
    lagged=t[:,None]-np.arange(DAY+1)
    q=q0[lagged[:,:DAY]]
    hist_c=c0[lagged]
    ch=np.log(hist_c[:,:-1]/hist_c[:,1:])
    h=h0[lagged[:,:DAY]]
    l=l0[lagged[:,:DAY]]
    f["depth"]=np.partition(q[:,:12],2,axis=1)[:,2]
    f["recent_high"]=np.argmax(h,axis=1)
    f["low_age"]=np.argmin(l,axis=1)
    f["prior_range"]=h[:,6:].max(axis=1)/l[:,6:].min(axis=1)-1
    f["break_size"]=close/h[:,1:37].max(axis=1)-1
    f["squeeze"]=np.std(ch[:,6:36],axis=1)/np.maximum(np.std(ch[:,36:],axis=1),1e-6)
    for k in (6,12,48,288):
        hi=h[:,:k].max(axis=1)
        lo=l[:,:k].min(axis=1)
        f["span"+str(k)]=hi/lo-1
        f["draw"+str(k)]=close/hi-1
        f["clv"+str(k)]=(close-lo)/np.maximum(hi-lo,1.e-10)
        f["vol"+str(k)]=np.std(ch[:,:k],axis=1,ddof=1)*np.sqrt(k)
        f["log_q"+str(k)]=np.log1p(q[:,:k].sum(axis=1))
        f["eff"+str(k)]=ch[:,:k].sum(axis=1)/np.maximum(np.abs(ch[:,:k]).sum(axis=1),1e-6)
    for k in [3,12,48]:
        f["burst"+str(k)]=np.log(np.maximum(1,q[:,:k].mean(axis=1))/np.maximum(q[:,k:].mean(axis=1),500.))
    f["vw_dev"]=close*q.sum(axis=1)/np.sum(q*hist_c[:,:DAY],axis=1)-1
    f["semivol"]=np.mean(np.maximum(ch,0)**2,axis=1)/(np.mean(ch**2,axis=1)+1e-10)
    f["in_run"]=np.max(np.cumsum(ch[:,::-1],axis=1)-np.minimum.accumulate(np.cumsum(ch[:,::-1],axis=1),axis=1),axis=1)
    f["rate_sum"]=np.nansum(a[lagged[:,:DAY],RATE],axis=1)
    f["rate_n"]=np.sum(np.isfinite(a[lagged[:,:DAY],RATE]),axis=1)
    for k in [1,3,6,12,48]:
        f["buy"+str(k)]=2*np.sum(a[lagged[:,:k],B].astype(float),axis=1)/q[:,:k].sum(axis=1)-1
    f["flow_shift"]=f["buy3"]-f["buy12"]
    f["ticket"]=np.log(q[:,:12].sum(axis=1)/np.maximum(a[lagged[:,:12],N].sum(axis=1),1))
    f["trade_burst"]=np.log(np.maximum(1,a[lagged[:,:3],N].mean(axis=1))/np.maximum(1,a[lagged[:,3:48],N].mean(axis=1)))
    f["candle_phase_sin"]=np.sin((t+offset+1)*2*np.pi/96)
    f["candle_phase_cos"]=np.cos((t+offset+1)*2*np.pi/96)
    return pd.concat([s,pd.DataFrame(f,dtype="float32")],axis=1)


def one(item):
    source,s=item
    a=bars(source,s)
    b=bars(source,"BTCUSDT")
    ix=np.flatnonzero(a[:,Q]>0)
    if len(ix)<12:
        return None
    lo=max(0,int(ix[0])-DAY)
    hi=int(ix[-1])+1
    a,b=a[lo:hi],b[lo:hi]
    chosen=detect(a,b)
    if not chosen:
        return None
    return feature_rows(a,b,chosen,START[source]+lo,s)


def build(source):
    use=[s for s in names(source) if s not in EXCLUDE and s not in ("BTCUSDT","ETHUSDT")]
    with ThreadPoolExecutor(4) as executor:
        rows=[]
        for n,r in enumerate(executor.map(one,[(source,s) for s in use])):
            if r is not None:
                rows.append(r)
            if n%100==0:
                print(source,n,flush=True)
    z=pd.concat(rows,ignore_index=True).sort_values(["t","sym"]).reset_index(drop=True)
    z=z.loc[~z.sym.eq(CASE)|(z.t>=WINS["case"][0])].reset_index(drop=True)
    assert z.t.between(START[source],END[source]-1).all() and not z.duplicated(["sym","t"]).any()
    assert np.isfinite(z[META[3:]].values).all() and not np.isinf(z.drop(columns="sym").values).any()
    z.to_parquet(STORE/f"{source}_events.parquet",index=False)
    stats=z.groupby([date(z.t).year,"stage"]).agg(n=("t","size"),syms=("sym","nunique"),flow=("buy48","count"))
    stats.to_csv(STORE/f"{source}_coverage.csv")
    print(stats,flush=True)
    print("Rows",len(z),"Missing flow",z.buy48.isna().sum(),flush=True)


if __name__=="__main__":
    for src in sys.argv[1:]:
        build(src)
