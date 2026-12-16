"""Separate historical outage audit from the signals. Never use full-day counts as predictors."""
from source import ROOT,V4,SRC,pd,np,sha
import json
def overview():
    manifest=pd.read_csv(ROOT/'manifest.csv')
    daily=[]
    summary={}
    for key,(folder,begin,end) in SRC.items():
        table=pd.read_csv(ROOT/f"{key}_coverage.csv")
        dates=pd.date_range(begin,end,freq="D",inclusive="left")
        scope=manifest[manifest.src.eq(key)]
        agg=np.zeros((len(dates),6),dtype="int64")
        zero_count=0
        for s in scope.sym.unique():
            z=np.load(ROOT/key/(s+".npy"),mmap_mode="r")
            p=np.load(V4/folder/(s+".npy"),mmap_mode="r")
            active=(np.isfinite(p[:,4])&(p[:,4]>0)).reshape(-1,288)
            finite=np.isfinite(z).reshape(-1,288)
            missing=active&~finite
            zero_count+=int((active&(z.reshape(-1,288)==0)).sum())
            agg[:,0]+=active.sum(axis=1)
            agg[:,1]+=missing.sum(axis=1)
            agg[:,2]+=active.any(axis=1)
            agg[:,3]+=missing.any(axis=1)
            agg[:,4]+=missing.all(axis=1)
            merged=np.load(ROOT/'daily_repair'/key/(s+'.npy'),mmap_mode='r')
            agg[:,5]+=(missing&np.isfinite(merged.reshape(-1,288))).sum(axis=1)
        daily.append(pd.DataFrame(agg,columns=["active","missing","active_assets","affected_assets","full_days","recovered"]).assign(src=key,date=dates))
        overlay=pd.read_csv(ROOT/'daily_repair'/'manifest.csv')
        overlay=overlay[overlay.src.eq(key)]
        final=pd.read_csv(ROOT/'daily_repair'/f'{key}_panels.csv')
        assert agg[:,5].sum()==final.added.sum()
        summary[key]=dict(extra_archives=int(overlay.status.eq('ok').sum()),recovered=int(final.added.sum()),
                           final_active_known=int(final.after.sum()),final_missing=int(final.missing.sum()),symbols=scope.sym.nunique(),requests=len(scope),files=int(scope.status.eq("ok").sum()),absent=int(scope.status.eq("absent").sum()),
                          bytes=int(scope.bytes.sum()),rows=int(table.rows.sum()),accepted=int(table.observed.sum()),active=int(table.active.sum()),
                          missing=int(table.active_missing.sum()),active_known=int(table.active_known.sum()),zero_active=zero_count,
                          median_available=float((table.groupby("sym").active_known.sum()/table.groupby("sym").active.sum()).median()),
                          proof_samples=len(pd.read_csv(ROOT/f"{key}_sample.csv")))
    d=pd.concat(daily,ignore_index=True)
    d.to_csv(ROOT/"daily.csv",index=False)
    assert int(d.missing.sum())==sum(k["missing"] for k in summary.values())
    print(json.dumps(summary,indent=2))
    print(d.nlargest(12,"missing").to_string(index=False))
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
if __name__=="__main__":
    overview()