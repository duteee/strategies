"""Post-freeze prediction quality. Complete event paths only, never used to remove an order."""
from rules7 import *
from labels7 import outcome,Y
from sklearn.metrics import roc_auc_score,average_precision_score

def metrics():
    verify(TESTED)
    rows=[]
    for tag in TAGS:
        p=scores(tag)
        src=source(tag)
        limit=WINS[tag][1]
        for h in HOURS:
            good=p.t+12*h+3<limit
            frame=p[good].reset_index(drop=True)
            tab=np.full((len(frame),len(Y)*2),np.nan)
            t=frame.t.to_numpy()-START[src]
            def work(item):
                sym,i=item
                a=bars(src,sym)[:limit-START[src]]
                with np.errstate(divide="ignore",invalid="ignore"):
                    for j in range(0,len(i),320):
                        v=i[j:j+320]
                        tab[v]=outcome(a,t[v],h*12)
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(work,frame.groupby("sym",sort=False).indices.items()))
            out=pd.DataFrame(tab,columns=[side+"_"+q for side in ("L","S") for q in Y])
            pd.concat([frame[SYMT],out],axis=1).to_parquet(DIAG/(tag+f"_targets{h}.parquet"),index=False)
            for side in ("L","S"):
                target=out[side+"_debit"]
                for stage,mask in [("all",np.ones(len(out),bool))]+[(k,frame["stage_"+str(i)].eq(1)) for i,k in enumerate(KIND)]:
                    valid=mask&target.notna()
                    y=target[valid]
                    f=frame[valid]
                    est=f[side+str(h)]
                    z=dict(tag=tag,h=h,group=stage,side=side,n=int(mask.sum()),complete=len(y),
                        rank_ic=float(est.corr(y,method="spearman")),mean=y.mean(),pred=est.mean(),
                        mean_net=out.loc[valid,side+"_net"].mean(),
                        mae=(np.minimum(y,1.)-est).abs().mean(),null_mae=np.minimum(y,1.).abs().mean())
                    if h==24:
                        tail=y.ge(.15)
                        profitable=y.gt(0.)
                        z.update(tail=tail.mean(),tail_ap=average_precision_score(tail,f[side+"tail"]),
                             tail_auc=roc_auc_score(tail,f[side+"tail"]),win=profitable.mean(),
                             hit_auc=roc_auc_score(profitable,f[side+"hit"]),hit_brier=((profitable.astype(float)-f[side+"hit"])**2).mean(),
                             base_ic=float(f[side+"base"].corr(y,method="spearman")))
                    rows.append(z)
            print(tag,h,len(out),flush=True)
    pd.DataFrame(rows).to_csv(DIAG/"prediction_quality.csv",index=False)
if __name__=="__main__": metrics()
