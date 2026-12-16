"""Outcome data are built only on windowed views, independently of the event scanner."""
from base import *
from stages import META

HOLD=DAY
GUARD=.15
DECISIONS=(36,72,144)
COST=.001
YCOLS="ret ret4 top bottom netlong netshort funding".split()


def load_events(source,case=False):
    x=pd.read_parquet(STORE/f"{source}_events.parquet")
    assert x.t.is_monotonic_increasing
    return x.loc[x.sym.eq(CASE)==case].reset_index(drop=True)


def state(a,i,d,side):
    """Observable at the close of d. Never read the subsequent execution VWAP here."""
    n=len(i)
    p=a[i,VW].astype(float)
    ids=i[:,None]+np.arange(int(d[0]-i[0])+1)
    np.testing.assert_array_equal(ids[:,-1],d)
    c=a[ids,C].astype(float)
    price=c[:,-1]
    path=side*(c/p[:,None]-1)
    q=a[ids,Q].astype(float)
    flow=a[ids[:,-12:],B].astype(float)
    value=a[ids[:,1:],RATE].astype(float)*a[ids[:,1:],MARK].astype(float)/p[:,None]
    t=np.column_stack([path[:,-1],path.min(axis=1),path.max(axis=1),
       path.max(axis=1)-path[:,-1],side*(price/c[:,-13]-1),side*(price/c[:,-4]-1),
       np.std(np.diff(np.log(c),axis=1),axis=1),np.std(np.diff(np.log(c[:,-13:]),axis=1),axis=1),
       np.log1p(q[:,-12:].sum(axis=1)),q[:,-12:].mean(axis=1)/np.maximum(1,q.mean(axis=1)),
       side*(2*flow.sum(axis=1)/np.maximum(1,q[:,-12:].sum(axis=1))-1),
       -side*np.nansum(value,axis=1),np.full(n,side)])
    return t.astype("float32")


def price_block(a,t,states=False):
    i=t+2
    m=len(t)
    rows=np.arange(m)
    ids=i[:,None]+np.arange(HOLD+1)
    p=a[i,VW].astype(float)
    vw=a[ids,VW].astype(float)
    c=a[ids,C].astype(float)
    rate=a[ids,RATE].astype(float)
    mark=a[ids,MARK].astype(float)
    active=np.isfinite(rate)
    ok=((vw>0)&(a[ids,Q]>0)&(c>0)&(~active|(mark>0))).all(axis=1)
    back=a[i[:,None]-np.arange(109),RATE]
    seen=np.isfinite(back)
    latest=np.where(seen.any(axis=1),-seen.argmax(axis=1),-109)
    stamps=np.where(active,np.arange(HOLD+1),-109)
    stamps[:,0]=latest
    age=np.arange(HOLD+1)-np.maximum.accumulate(stamps,axis=1)
    ok&=(age.max(axis=1)<=108)
    carry=np.nan_to_num(rate*mark)
    carry[:,0]=0.
    total=np.cumsum(carry,axis=1)
    y=dict(ret=vw[:,-1]/p-1,ret4=vw[:,48]/p-1,top=a[ids[:,1:-1],H].max(axis=1)/p-1,
           bottom=a[ids[:,1:-1],L].min(axis=1)/p-1,funding=total[:,-1]/p)
    extend=[]
    for side,k in [(1,"netlong"),(-1,"netshort")]:
        loss=side*(c[:,:-1]/p[:,None]-1)<=-GUARD
        stop=np.where(loss.any(axis=1),loss.argmax(axis=1),HOLD)
        j=np.minimum(HOLD,stop+2)
        px=vw[rows,j]
        y[k]=(side*(px-p-total[rows,j])-COST*(p+px))/p
        if states:
            details={}
            for h,next_h in zip(DECISIONS,(*DECISIONS[1:],HOLD)):
                # d is observed 2 bars before the hypothetical execution. Exit at guard first.
                d=t+h
                ready=(stop>h-2)&ok
                u=np.minimum(next_h,j)
                inc=(side*(vw[rows,u]-vw[:,h]-(total[rows,u]-total[:,h]))-
                     COST*(vw[rows,u]-vw[:,h]))/vw[:,h]
                details[h]=(state(a,i,d,side),ready,inc,vw[rows,u]/vw[:,h])
            extend.append(details)
    y=np.column_stack([y[k] for k in YCOLS])
    y[~ok]=np.nan
    return y,extend


def responses(z,source,right,states=False):
    origin=START[source]
    assert right<=END[source] and z.t.min()>=origin
    raw=np.full((len(z),len(YCOLS)),np.nan)
    details={h:[] for h in DECISIONS}
    for sym,loc in z.groupby("sym",observed=True,sort=False).indices.items():
        valid=loc[z.t.values[loc]+HOLD+3<=right]
        if not len(valid):
            continue
        a=bars(source,sym)
        for j in range(0,len(valid),512):
            ix=valid[j:j+512]
            with np.errstate(invalid="ignore",divide="ignore"):
                raw[ix],group=price_block(a,z.t.values[ix]-origin,states)
            for part in group:
                for h,(x,ready,inc,ratio) in part.items():
                    details[h].append((x,ready,inc,ratio))
    if states:
        details={h:[np.concatenate(col) for col in zip(*ls)] for h,ls in details.items()}
    return pd.DataFrame(raw,columns=YCOLS),details


def build(source):
    # Save predictors of decisions and their historical transitions for eligible development rows only.
    x=load_events(source)
    lim=WINS["test"][0] if source=="recent" else tick("2024-01-01")
    x=x[x.t+DAY+3<=lim].reset_index(drop=True)
    y,_=responses(x,source,lim)
    pd.concat([x[["sym","t"]],y],axis=1).to_parquet(STORE/f"{source}_development.parquet",index=False)
    print(source,"training events",len(x),"known",y.ret.notna().sum(),flush=True)

if __name__=="__main__":
    for src in sys.argv[1:]:
        build(src)
