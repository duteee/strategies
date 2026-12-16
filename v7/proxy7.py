"""Causal approximations, never advertised as the exchange's transmitted estimate."""
from base7 import *
PRC=["premium","p15","p60","p240","p480","p_shift","index_move","proxy","ready",
     "pred","charge8","shock_rate","near","premium_sd"]

def estimate(v,i,age,period,eta,last):
    """Use strictly earlier five-minute premium closes; project missing future samples with a causal mean."""
    i=np.asarray(i,dtype=int)
    last=np.asarray(last,float)
    age=np.asarray(age,float)
    period=np.asarray(period,float)
    stable=np.isfinite(period)&np.isfinite(age)&np.isfinite(eta)
    proxy=np.full(len(i),np.nan)
    for per in (12,24,48,96):
        row=np.flatnonzero(stable&(period==per)&(age>=3)&(age<per)&(i>=age))
        if not len(row):
            continue
        a=age[row].astype(int)
        u=np.arange(per)
        ix=i[row,None]-a[:,None]+u
        known=u<a[:,None]
        # Index clipping comes before gathering. Even unavailable future entries are never read.
        past=v[np.minimum(ix,i[row,None]-1)].astype(float)
        recent=v[i[row,None]-np.arange(1,4)].astype(float).mean(axis=1)
        points=np.where(known,past,recent[:,None])
        weights=np.ones(per) if per==12 else np.arange(1,per+1)
        avg=np.sum(points*weights,axis=1)/weights.sum()
        proxy[row]=np.clip((avg+np.clip(.0001-avg,-.0005,.0005))*(per/96.),-.025,.025)
    return proxy,np.where(np.isfinite(proxy),proxy,np.where(stable,last,np.nan))

def features(v,t,q):
    assert t.min()>=96
    obs=v[t[:,None]-np.arange(1,97)].astype(float)
    p1=obs[:,0]
    p3,p12,p48,p96=[obs[:,:k].mean(axis=1) for k in (3,12,48,96)]
    def value(k):
        return q[k].to_numpy(dtype=float)
    last,period,eta,age=[value(k) for k in ("last","period","eta","age")]
    proxy,pred=estimate(v,t,age,period,eta,last)
    return np.column_stack([p1,p3,p12,p48,p96,p3-p12,value("r12")-(p1-obs[:,12]),
             proxy,np.isfinite(proxy),pred,pred*96/period,pred-last,pred*(eta<=6),obs[:,:12].std(axis=1)])

def one(src,sym,g):
    a=bars(src,sym)
    v=premium(src,sym)
    clock=compute(a[:,RATE])
    ticks=g.t.to_numpy()-START[src]
    for name in ("period","age","last","previous","eta","stable"):
        np.testing.assert_allclose(clock[name][ticks],g[name].to_numpy(),rtol=1e-6,atol=1e-11,equal_nan=True)
    tab=features(v,ticks,g)
    ix=np.flatnonzero(clock["eta"]==6)
    info=[clock[k][ix] for k in ("age","period","eta","last")]
    proxy,pred=estimate(v,ix,*info)
    assert np.isfinite(pred).all()
    return tab,pd.DataFrame(dict(sym=sym,t=ix+START[src],due=ix+START[src]+6,
                  period=info[1].astype("int16"),last=info[3],proxy=proxy,pred=pred))

def build(src):
    x=pd.read_parquet(DATA/(src+"_events.parquet"))
    groups=x.groupby("sym",sort=False,observed=True).indices
    tasks=[]
    arr=np.zeros((len(x),len(PRC)),np.float32)
    paths=[]
    for sym in groups:
        p=ROOT/"premium"/"daily_repair"/src/(sym+".npy")
        if p.exists():
            paths.append(p)
    assert len(paths)==len(groups)
    before={p:digest(p) for p in paths}
    def apply(item):
        s,idx=item
        data,sched=one(src,s,x.iloc[idx])
        arr[idx]=data
        return sched
    with ThreadPoolExecutor(4) as p:
        tasks=list(p.map(apply,groups.items()))
    sched=pd.concat(tasks,ignore_index=True)
    assert not sched.duplicated(SYMT).any()
    sched.to_parquet(DATA/f"{src}_schedule.parquet",index=False)
    out=pd.concat([x[SYMT],pd.DataFrame(arr,columns=PRC)],axis=1)
    assert out.ready.mean()>.5 and not np.isinf(arr).any()
    out.to_parquet(DATA/f"{src}_premium.parquet",index=False)
    assert all(digest(p)==h for p,h in before.items())
    seal(DATA/f"{src}_premium.sha256",paths)
    print(src,"schedules",len(sched),"premium",(sched.proxy.notna()).sum(),"event closes",out.premium.count(),"proxy",int(out.ready.sum()))

def attach(src):
    x=pd.read_parquet(DATA/f"{src}_events.parquet")
    z=pd.read_parquet(DATA/f"{src}_premium.parquet")
    pd.testing.assert_frame_equal(x[SYMT],z[SYMT],check_exact=True)
    return pd.concat([x,z[PRC]],axis=1)

if __name__=="__main__":
    for src in sys.argv[1:]:
        build(src)
