"""Post-evaluation discrimination check, known outcomes only. No new trading rule."""
from base import *
from sklearn.metrics import roc_auc_score

D=OUT/"diagnostics"


def concordance(score,positive,week,n):
    """Count positive/negative concordant pairs by week of each observation, with 0.5 per tie."""
    pos=np.bincount(week[positive],minlength=n)
    neg=np.bincount(week[~positive],minlength=n)
    mat=np.zeros((n,n))
    for j in np.flatnonzero(neg):
        z=np.sort(score[(week==j)&~positive])
        a=np.searchsorted(z,score[positive],"left")
        b=np.searchsorted(z,score[positive],"right")
        mat[:,j]=np.bincount(week[positive],weights=(a+b)*.5,minlength=n)
    return pos,neg,mat


def statistic(parts,w):
    pos,neg,mat=parts
    denom=(w@pos)*(w@neg)
    z=((w@mat)*w).sum(axis=1)
    return np.divide(z,denom,out=np.full(len(z),np.nan),where=denom>0)


def check_implementation():
    p=np.array([1,0,1,1,0,0,1,0])>0
    v=np.array([0.,0.,1.,.1,.2,.4,.1,1.])
    g=np.arange(len(p))%3
    weights=np.array([[1,1,1,0],[1,0,2,1],[2,1,0,1],[0,0,0,4]],float)
    a=statistic(concordance(v,p,g,4),weights)
    assert np.isnan(a[-1])
    for u,ans in zip(weights[:-1],a):
        np.testing.assert_allclose(ans,roc_auc_score(p,v,sample_weight=u[g]),atol=1e-14)


def run():
    check_implementation()
    out=[]
    for ix,tag in enumerate(("valid","external","test","qlib")):
        x=pd.read_parquet(D/(tag+"_labels.parquet"))
        f=x[x.ret.notna()&x.stage.isin([0,1])]
        assert not f.sym.eq(CASE).any()
        l,r=WINS[tag]
        n=int(np.ceil((r-l)/(7*DAY)))
        week=((f.t.values-l)//(7*DAY)).astype(int)
        rng=np.random.default_rng(SEED+500+ix)
        weights=rng.multinomial(n,np.full(n,1./n),size=20000).astype(float)
        for y in (.2,.5):
            u=f["u20" if y==.2 else "u50"].values
            big=(abs(f.ret.values)>=y)
            pos=f.ret.values>=y
            s=concordance(u[big],pos[big],week[big],n)
            auc=roc_auc_score(pos[big],u[big])
            np.testing.assert_allclose(auc,statistic(s,np.ones((1,n)))[0],atol=1e-12)
            a=statistic(s,weights)
            lo,hi=np.nanquantile(a,[.025,.975])
            out.append(dict(tag=tag,barrier=y,n=len(f),up=int(pos.sum()),down=int((big&~pos).sum()),
                     up_auc=roc_auc_score(pos,u),abs_auc=roc_auc_score(big,u),conditional_auc=auc,
                     lo=lo,hi=hi,valid_draws=int(np.isfinite(a).sum()),weeks=n))
    frame=pd.DataFrame(out)
    frame.to_csv(D/"tail_discrimination.csv",index=False)
    print(frame.round(4).to_string(index=False))


if __name__=="__main__":
    run()
