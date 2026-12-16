"""Real-time feature snapshots and separately bounded outcomes."""
from context import *
from extend import patched
import targets,learn
from concurrent.futures import ThreadPoolExecutor

META=learn.META
keys=["sym","t"]
sequence=["change","market","high","low","location","turnover","flow","count","size","impact","missing"]
static=["up_run","persistence","activity","hhi","drift","absorb","pressure","ret_per_flow","size_grow","arrival","recovery","up_share"]


def past(a,btc,t):
    # Values ordered oldest to newest. Every slice ends at the decision bar.
    idx=t[:,None]+np.arange(-23,1)
    eq=a[idx,C].astype(float)
    ref=a[idx-1,C].astype(float)
    hp=a[idx,H].astype(float)
    lp=a[idx,L].astype(float)
    q=a[idx,Q].astype(float)
    bv=a[idx,B].astype(float)
    trades=a[idx,N].astype(float)
    missing=~(np.isfinite(bv)&np.isfinite(trades)&(q>0))
    with np.errstate(divide="ignore",invalid="ignore"):
        r=np.log(eq/ref)
        market=np.log(btc[idx,C].astype(float)/btc[idx-1,C])
        size=np.log1p(q/np.maximum(trades,1))
        imbalance=2*bv/np.maximum(q,1.)-1.
        imbalance[missing]=0.
        impulse=r/(np.sqrt(q/1.e6)+.05)
        turn=np.log1p(q)
        count=np.log1p(trades)
        loc=(eq-lp)/np.maximum(1e-10,hp-lp)-.5
        full=np.stack([r,market,np.log(hp/eq),np.log(eq/lp),loc,turn,imbalance,count,size,impulse,missing],axis=-1)
        current=q[:,-6:]
        weights=current/np.maximum(1.,current.sum(1,keepdims=True))
        shift=np.log(eq[:,-1]/eq[:,-7])
        delta=(weights*imbalance[:,-6:]).sum(1)
        path=np.abs(r[:,-6:]).sum(1)+1.e-6
        pos=(imbalance[:,-6:]>0).astype(int)
        dry=1.-(eq[:,-1]-lp[:,-6:].min(1))/np.maximum(1e-12,hp[:,-6:].max(1)-lp[:,-6:].min(1))
        summary=np.stack([np.cumprod(pos[:,::-1],axis=1).sum(1),pos.mean(1),
                           turn[:,-3:].mean(1)-turn[:,:-3].mean(1),(weights**2).sum(1),
                           impulse[:,-3:].sum(1),delta-shift/path,delta*dry,shift/(.05+np.abs(delta)),
                           size[:,-3:].mean(1)-size[:,-12:-3].mean(1),count[:,-3:].mean(1)-count[:,-12:-3].mean(1),
                           r[:,-1]-r[:,-3:-1].mean(1),(weights*(r[:,-6:]>0)).sum(1)],axis=1)
        summary[missing[:,-6:].any(1),:]=np.nan
    return np.where(np.isfinite(full),full,np.nan).astype("float32"),np.where(np.isfinite(summary),summary,np.nan).astype("float32")


def outcomes(a,btc,t,beta):
    with np.errstate(divide="ignore",invalid="ignore"):
        raw,_=targets.price_block(a,t,False)
        i=t+2
        price=a[i,VW].astype(float)
        stopped=(a[i[:,None]+np.arange(DAY),C].astype(float)<=price[:,None]*(1.-targets.GUARD)).any(axis=1)
        bm=btc[i+DAY,VW].astype(float)/btc[i,VW]-1
        relative=raw[:,0]-beta*bm
        extra=np.column_stack([stopped,bm,relative])
        extra[~np.isfinite(raw[:,0])]=np.nan
    return np.column_stack([raw,extra])


def build_input(src):
    x=pd.read_parquet(HOME/"features.parquet")
    f=x[x.t.between(START[src],END[src]-1)].reset_index(drop=True)
    del x
    assert not f.duplicated(keys).any() and f.t.is_monotonic_increasing
    assert not set(f.sym)&(EXCLUDE|{"BTCUSDT","ETHUSDT"})
    assert f.t.loc[f.sym==CASE].ge(WINS["case"][0]).all()
    shape=(len(f),24,len(sequence))
    seq=np.lib.format.open_memmap(HOME/f"{src}_seq.npy","w+",dtype="<f4",shape=shape)
    tab=np.full((len(f),len(static)),np.nan,dtype="float32")
    base=bars(src,"BTCUSDT")
    t=f.t.values-START[src]
    def write(item):
        sym,indices=item
        a=patched(src,sym)
        for i in range(0,len(indices),512):
            loc=indices[i:i+512]
            assert t[loc].min()>=DAY
            seq[loc],tab[loc]=past(a,base,t[loc])
    groups=f.groupby("sym",observed=True,sort=False).indices
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(write,groups.items()))
    seq.flush()
    z=pd.concat([f,pd.DataFrame(tab,columns=static)],axis=1)
    assert not np.isinf(z.drop(columns="sym").values).any()
    z.to_parquet(HOME/f"{src}_x.parquet",index=False)
    print(src,shape,z.shape,"missing sequence",np.isnan(seq).sum(),flush=True)


def make_y(src,use):
    f=pd.read_parquet(HOME/f"{src}_x.parquet",columns=["sym","t","beta"])
    limit={"recent":WINS["test"][0],"history":tick("2024-01-01")}[src] if use=="dev" else END[src]
    f=f[f.t+DAY+3<=limit].reset_index(drop=True)
    if use=="dev":
        assert not f.sym.eq(CASE).any()
    columns=targets.YCOLS+["stopped","bm","relative"]
    y=np.full((len(f),len(columns)),np.nan)
    base=bars(src,"BTCUSDT")
    t=f.t.values-START[src]
    beta=f.beta.values
    def write(item):
        sym,indices=item
        a=bars(src,sym)
        for i in range(0,len(indices),512):
            loc=indices[i:i+512]
            y[loc]=outcomes(a,base,t[loc],beta[loc])
    groups=f.groupby("sym",observed=True,sort=False).indices
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(write,groups.items()))
    v=pd.concat([f[keys],pd.DataFrame(y,columns=columns)],axis=1)
    if use=="full":
        dev=pd.read_parquet(HOME/f"{src}_dev.parquet")
        pd.testing.assert_frame_equal(dev,v.iloc[:len(dev)],check_exact=True)
    v.to_parquet(HOME/f"{src}_{use}.parquet",index=False)
    print(src,use,"known",v.ret.notna().sum(),"incomplete",v.ret.isna().sum(),flush=True)


if __name__=="__main__":
    for src in ("history","recent"):
        if sys.argv[1]=="x":
            build_input(src)
        elif sys.argv[1]=="dev":
            make_y(src,"dev")
        elif sys.argv[1]=="full":
            check(HOME/"predictions.sha256")
            make_y(src,"full")
        else:
            raise ValueError(sys.argv[1])
