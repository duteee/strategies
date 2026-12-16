"""Causal post-run failure, continuation and funding events. No future price labels."""
from base7 import *
from stages import high,low,lag,total,spaced,feature_rows
from dataset import past,static

def pick(a,btc,clk):
    n=len(a)
    if n<DAY+1:
        return None
    ix=np.arange(n)
    c,h,l,q=[a[:,j].astype(float) for j in (C,H,L,Q)]
    b0=btc[:,C].astype(float)
    ok=(ix>=DAY)&(total(np.isfinite(c)&(c>0)&(l>0)&np.isfinite(h),DAY+1)==DAY+1)
    ok&=(low(q,12)>0)&(total(q,12)>=1.e6)&(q>=5.e4)&(clk["age"]<=108)
    dayhi=high(h,DAY)
    daylo=low(l,DAY)
    ok&=(dayhi/daylo>=1.08)
    j=np.flatnonzero(ok)
    for i in range(0,len(j),8192):
        t=j[i:i+8192]
        ok[t]&=np.partition(q[t[:,None]-np.arange(12)],2,axis=1)[:,2]>=1e4
    r3=c/lag(c,3)-1
    r6=c/lag(c,6)-1
    b3=b0/lag(b0,3)-1
    recent=total(q,3)
    burst=recent/np.maximum((total(q,75)-recent)/24.,25000.)
    pull=c/dayhi-1
    # Age of the latest NEW rolling 24h high. The value expires by the 24h lookback.
    newhi=h>=dayhi
    peak=np.maximum.accumulate(np.where(newhi,ix,-99999))
    age=ix-peak
    # A high stamped at j can use lows through j-1 only, including prior day's history.
    strength=h/lag(low(l,DAY))-1
    run=high(strength,DAY)
    active=ok&(run>=.18)
    launch=ok&(c>lag(high(h,36)))&(r3>=.015)&(r3-b3>=.012)&(burst>=2.)&(r6<.085)
    highvol=(high(q,6)>=2.5*np.maximum(total(q,72)/72,1e4))
    reject=active&(age<=5)&(pull<=-.018)&(pull>=-.12)&highvol&(c<a[:,O])&(c<lag(c))
    roll=active&(age>=6)&(age<=72)&(pull<=-.035)&(pull>=-.27)&(r3-b3<=-.01)&(c<lag(low(l,6)))
    cool=active&(age>72)&(age<DAY)&(pull<=-.06)&(pull>=-.40)&(c<lag(low(l,12)))&(r6<0)
    pre=active&(clk["eta"]==6)
    post=active&(clk["age"]==1)
    flags=[launch,reject,roll,cool,pre,post]
    prior=np.maximum.accumulate(np.where(launch,ix,-99999))
    # A single symbol-time can have several flags, but is represented by one feature row.
    bits=np.zeros((n,6),dtype="bool")
    for k,m in enumerate(flags):
        indices=np.flatnonzero(m)
        if k<4:
            indices=spaced(indices,48)
        bits[indices,k]=True
    chosen=np.flatnonzero(bits.any(axis=1))
    if not len(chosen):
        return None
    z=bits[chosen]
    times=chosen
    stage=z.argmax(axis=1)
    args=[]
    for k in range(6):
        j=times[stage==k]
        if len(j):
            args.append((j,k,prior[j-1],j-clk["age"][j].astype(int),run[j]))
    t=np.concatenate([u[0] for u in args])
    return args,t,bits[t],np.minimum(age[t],DAY),peak[t],strength[t]

def snapshot(a,btc,offset,sym):
    clk=compute(a[:,RATE])
    picked=pick(a,btc,clk)
    if picked is None:
        return
    args,t,bits,age,peak,strength=picked
    f=feature_rows(a,btc,args,offset,sym)
    # V4 feature_rows uses t for rate_sum and rate_n; replace both with information through t-1.
    vals=a[t[:,None]-np.arange(1,DAY+1),RATE].astype(float)
    f["rate_sum"]=np.nansum(vals,axis=1).astype("float32")
    f["rate_n"]=np.isfinite(vals).sum(axis=1).astype("float32")
    np.testing.assert_allclose(f.last_rate,clk["last"][t],rtol=1.e-6)
    for k in range(6):
        f["stage_"+str(k)]=bits[:,k].astype("float32")
    meta={k:w[t] for k,w in clk.items()}
    meta["peak_age"]=age
    meta["peak_gain"]=strength
    # Avoid using a future confirmed pivot or backward filling before a new high.
    pk=np.where(age>=DAY,t,peak)
    q=a[:,Q].astype(float)
    for length in (3,12,36):
        u=t[:,None]-np.arange(length)
        p=pk[:,None]-np.arange(length)
        meta[f"cool{length}"]=np.log(np.maximum(1.,q[u].sum(axis=1))/np.maximum(1.,q[p].sum(axis=1)))
        for flag,j in (("now",u),("high",p)):
            flow=a[j,B].astype(float)
            meta[f"{flag}_flow{length}"]=2*flow.sum(axis=1)/np.maximum(q[j].sum(axis=1),1.)-1
    meta["since_high"]=a[t,C]/a[pk,H]-1
    meta["down_speed"]=meta["since_high"]/np.sqrt(age+1)
    meta["range_loss"]=a[t,C]/a[t,L]-1
    meta["time_to_funding"]=np.nan_to_num(meta["eta"],nan=999.)
    meta["rate_diff"]=meta["last"]-meta["previous"]
    meta["rate_per_hour"]=meta["last"]*12/meta["period"]
    meta["age_list"]=np.minimum(90.,(np.cumsum(q>0)[t]/DAY))
    extra=np.concatenate([past(a,btc,t[i:i+512])[1] for i in range(0,len(t),512)])
    z=pd.concat([f,pd.DataFrame(meta,dtype="float32"),pd.DataFrame(extra,columns=static)],axis=1)
    assert not z.columns.duplicated().any()
    return z

def one(item):
    src,sym=item
    a=patched(src,sym)
    btc=bars(src,"BTCUSDT")
    live=np.flatnonzero(a[:,Q]>0)
    if len(live)<12: return
    i=max(0,int(live[0])-DAY)
    j=live[-1]+1
    with np.errstate(divide="ignore",invalid="ignore"):
        z=snapshot(a[i:j],btc[i:j],START[src]+i,sym)
    if z is None:
        return
    return z.loc[z.t>=WINS["case"][0]] if sym==CASE else z

def build(src):
    frames=[]
    with ThreadPoolExecutor(4) as pool:
        for i,f in enumerate(pool.map(one,[(src,k) for k in allowed(src)])):
            if f is not None:
                frames.append(f)
            if i%100==0: print(src,i,flush=True)
    x=pd.concat(frames,ignore_index=True).sort_values(["t","sym"]).reset_index(drop=True)
    assert not x.duplicated(SYMT).any() and x.t.between(START[src],END[src]-1).all()
    assert np.isfinite(x[META[3:]]).all().all() and not np.isinf(x.drop(columns="sym")).any().any()
    x.to_parquet(DATA/f"{src}_events.parquet",index=False)
    tab=x[["stage_"+str(i) for i in range(6)]].groupby(date(x.t).year).sum().astype(int)
    tab.columns=KIND
    tab.to_csv(DATA/(src+"_coverage.csv"))
    print("rows",x.shape,"\n",tab,flush=True)
if __name__=="__main__":
    for src in sys.argv[1:]:
        build(src)
