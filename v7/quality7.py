"""After freeze only: compare point-in-time estimates with observed settlement rates, not strategy selection."""
from base7 import *
def estimates():
    result=[]
    for src in ("history","recent"):
        raw=pd.read_parquet(DATA/(src+"_schedule.parquet"))
        events=pd.read_parquet(DATA/(src+"_events.parquet"),columns=SYMT+["stage_4"])
        keys=events[events.stage_4.eq(1)][SYMT]
        raw["event"]=pd.MultiIndex.from_frame(raw[SYMT]).isin(pd.MultiIndex.from_frame(keys))
        assert raw.event.sum()==len(keys)
        realized=np.full(len(raw),np.nan)
        next_t=np.full(len(raw),np.nan)
        for sym,loc in raw.groupby("sym",sort=False).indices.items():
            a=bars(src,sym)
            due=raw.due.to_numpy()[loc]-START[src]
            t=due-6
            obs=np.flatnonzero(np.isfinite(a[:,RATE]))
            j=obs.searchsorted(t,side="left")
            hit=j<len(obs)
            next_t[loc[hit]]=obs[j[hit]]+START[src]
            within=due<len(a)
            realized[loc[within]]=a[due[within],RATE]
        raw["actual"]=realized
        raw["next"]=next_t
        raw["hit"]=raw.due.eq(next_t)&np.isfinite(realized)
        raw[raw.event].to_parquet(DIAG/(src+"_settlements.parquet"),index=False)
        for tag in (("external",) if src=="history" else ("valid","test","case")):
            left,right=WINS[tag]
            data=raw[raw.t.ge(left)&raw.due.lt(right)&raw.sym.eq(CASE).eq(tag=="case")]
            for pool in ("all","event"):
                u=data.loc[data.event] if pool=="event" else data
                for grp,mask in (("issued",u.hit),("large",u.hit&u.actual.abs().ge(.001)),
                                 ("negative",u.hit&u.pred.le(-.0005)),("forecast5",u.hit&u.pred.abs().ge(.0005))):
                    z=u.loc[mask]
                    a=z.actual
                    result.append(dict(tag=tag,pool=pool,subset=grp,issued=len(u),exact=int(u.hit.sum()),n=len(a),
                      fallback=int(z.proxy.isna().sum()),mae_last=(z["last"]-a).abs().mean()*10000,
                      mae_pred=(z.pred-a).abs().mean()*10000,bias=(z.pred-a).mean()*10000,
                      actual_mean=a.mean()*10000,forecast=z.pred.mean()*10000,negative_rate=a.le(-.0005).mean(),
                      sign_match=(np.sign(a)==np.sign(z.pred)).mean() if len(z) else np.nan))
    q=pd.DataFrame(result)
    q.to_csv(DIAG/"proxy.csv",index=False)
    print(q.query("tag=='test'").round(5).to_string(index=False))
if __name__=="__main__":estimates()
