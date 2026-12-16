"""Development targets only. Each five-minute close can trigger its own side's protective exit."""
from base7 import *
import time
Y=["price","net","debit","protected","tail","hit","pay"]
def outcome(a,t,h):
    ix=t[:,None]+2+np.arange(h+1)
    u=np.arange(len(t))
    p=a[t+2,VW].astype(float)
    vw=a[ix,VW].astype(float)
    c=a[ix,C].astype(float)
    fee=a[ix,RATE].astype(float)
    active=np.isfinite(fee)
    marks=a[ix,MARK].astype(float)
    ok=((vw>0)&(a[ix,Q]>0)&(c>0)&(~active|(marks>0))).all(axis=1)
    back=np.isfinite(a[t[:,None]+2-np.arange(109),RATE])
    age=np.where(back.any(axis=1),-back.argmax(axis=1),-109)
    stamp=np.where(active,np.arange(h+1),-109)
    stamp[:,0]=age
    recent=np.maximum.accumulate(stamp,axis=1)
    ok&=(np.arange(1,h+1)-recent[:,:-1]).max(axis=1)<=108
    carry=np.nan_to_num(fee*marks)
    carry[:,0]=0.
    z=[]
    for side in (1,-1):
        loss=side*(c[:,:-1]/p[:,None]-1)<=-.15
        j=np.minimum(h,np.where(loss.any(axis=1),loss.argmax(axis=1)+2,h))
        end=vw[u,j]
        cash=side*(end-p)
        price=(cash-.001*(p+end))/p
        flow=-side*carry
        pay=np.cumsum(flow,axis=1)[u,j]/p
        net=price+pay
        debit=price+np.cumsum(np.minimum(flow,0.),axis=1)[u,j]/p
        z.extend([price,net,debit,j<h,net>=.15,net>0,pay])
    block=np.column_stack(z)
    block[~ok]=np.nan
    return block

def make(src):
    data=pd.read_parquet(DATA/f"{src}_events.parquet",columns=SYMT)
    limit=tick("2024-01-01") if src=="history" else tick("2026-01-01")
    f=data[data.t+3+HOURS[0]*12<=limit].reset_index(drop=True)
    assert not f.sym.eq(CASE).any()
    t=f.t.values-START[src]
    y={h:np.full((len(f),len(Y)*2),np.nan) for h in HOURS}
    def work(item):
        sym,idx=item
        a=bars(src,sym)
        # The largest allowed index is one bar before the development boundary.
        a=a[:limit-START[src]]
        for h in HOURS:
            i=idx[t[idx]+h*12+3<=len(a)]
            for j in range(0,len(i),320):
                p=i[j:j+320]
                with np.errstate(invalid="ignore",divide="ignore"):
                    y[h][p]=outcome(a,t[p],h*12)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(work,f.groupby("sym",sort=False).indices.items()))
    for h in HOURS:
        col=[k+"_"+label for k in ("L","S") for label in Y]
        z=pd.concat([f,pd.DataFrame(y[h],columns=col)],axis=1)
        valid=z.t+3+h*12<=limit
        z=z[valid]
        assert z.L_net.notna().equals(z.S_net.notna())
        assert not np.isinf(z[col]).any().any()
        z.to_parquet(DATA/f"{src}_dev{h}.parquet",index=False)
        print(src,h,len(z),z.L_net.count(),flush=True)

if __name__=="__main__":
    for src in sys.argv[1:]: make(src)
