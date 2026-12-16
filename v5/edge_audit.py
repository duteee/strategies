"""Independently reconstruct complete label availability and compare exact funding and VWAP edge cases."""
from context import *
from fit_tree import LABELS,FOLDS
D=OUT/"diagnostics"

def edges(a,i):
    ids=i[:,None]+np.arange(DAY+1)
    active=np.isfinite(a[ids,RATE])
    age0=np.isfinite(a[i[:,None]-np.arange(109),RATE])
    last=np.where(age0.any(1),-age0.argmax(1),-109)
    marks=a[ids,MARK]
    vw=a[ids,VW]
    prior=np.where(active,np.arange(DAY+1),-109)
    prior[:,0]=last
    previous=np.maximum.accumulate(prior,axis=1)
    age=np.arange(DAY+1)-previous
    # Age observed immediately BEFORE the new rate arrives, as in the ledger's dated gaps.
    gap=np.where(active[:,1:],age[:,:-1]+1,0).max(axis=1)
    hit109=(gap==109)
    valid=(a[ids,Q]>0).all(1)&(a[ids,C]>0).all(1)&(~active|(marks>0)).all(1)&(age.max(axis=1)<=108)
    ok=valid&(vw>0).all(1)
    only_middle=valid&(vw[:,0]>0)&(vw[:,-1]>0)&~(vw[:,1:-1]>0).all(1)
    return np.column_stack([ok,hit109,ok&hit109,only_middle])


def audit(src):
    x=pd.read_parquet(HOME/f"{src}_full.parquet",columns=["sym","t","ret"])
    result=np.empty((len(x),4),dtype=bool)
    for sym,indices in x.groupby("sym",observed=True).indices.items():
        a=bars(src,sym)
        for j in range(0,len(indices),512):
            subset=indices[j:j+512]
            result[subset]=edges(a,x.t.values[subset]-START[src]+2)
    y=pd.DataFrame(result,columns=["known","gap109","known_gap109","only_middle"])
    assert np.array_equal(x.ret.notna(),y.known)
    return pd.concat([x[["t","sym"]],y],axis=1)


def run():
    hist=audit("history")
    rec=audit("recent")
    data=pd.concat([hist,rec],ignore_index=True)
    data[data.gap109|data.only_middle].to_csv(D/"edge_rows.csv",index=False)
    out=[]
    for key,spec in FOLDS.items():
        a=hist if spec[0]=="history" else rec
        limit=tick(spec[1])-62*DAY-3
        z=a[(a.t<=limit)&a.sym.ne(CASE)]
        cfg=json.loads((FIT/key/"design.json").read_text())
        assert z.known.sum()==cfg["training"]
        out.append(dict(window=key,n=len(z),**z.iloc[:,2:].sum().to_dict()))
    for tag in ("external","valid","test","qlib","case"):
        l,r=WINS[tag]
        z=data[(data.t>=l)&(data.t+DAY+3<r)&data.sym.eq(CASE).eq(tag=="case")]
        out.append(dict(window=tag,n=len(z),**z.iloc[:,2:].sum().to_dict()))
    report=pd.DataFrame(out)
    report.to_csv(D/"edge_windows.csv",index=False)
    summary=[]
    for tag in ("external","valid","test","case"):
        for key in LABELS:
            x=pd.read_parquet(OUT/tag/(key+"_trades.parquet"))
            if x.empty:
                continue
            z=x.merge(data,on=["sym","t"],how="left",validate="one_to_one")
            assert z.known.notna().all()
            summary.append(dict(tag=tag,key=key,trades=len(z),missing_label=(~z.known).sum(),
                   gap109=z.known_gap109.sum(),actually_flagged=(z.known_gap109&z.bad_rate).sum(),
                   only_middle=z.only_middle.sum(),only_middle_unpenalized=(z.only_middle&~z.anomaly).sum(),
                   missing_unpenalized=(~z.known&~z.anomaly).sum()))
    pd.DataFrame(summary).to_csv(D/"edge_accounts.csv",index=False)
    print(report.to_string(index=False))

if __name__=="__main__":
    run()
