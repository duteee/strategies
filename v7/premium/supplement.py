"""Optional archive supplement. Never mutate the monthly panels. Only fill previously missing active ticks with direct 5m observations."""
from source import *
from align import parse,millis,LOG
D=ROOT/"daily_repair"

def planned():
    D.mkdir(exist_ok=True)
    monthly=pd.read_csv(ROOT/"manifest.csv")
    jobs=[]
    for key,(folder,begin,end) in SRC.items():
        months=monthly[monthly.src.eq(key)]
        bounds=months[months.status.eq("ok")&months.period.str.len().eq(7)]
        for sym,g in bounds.groupby("sym"):
            out=np.load(ROOT/key/(sym+".npy"),mmap_mode="r")
            data=np.load(V4/folder/(sym+".npy"),mmap_mode="r")
            need=np.isnan(out)&(data[:,4]>0)&np.isfinite(data[:,4])
            if not need.any(): continue
            elig=np.zeros(len(out),dtype=bool)
            for r in g.itertuples():
                elig[r.lo:r.hi]=True
            days=np.flatnonzero((need&elig).reshape(-1,288).any(1))
            for d in days:
                period=(pd.Timestamp(begin)+pd.Timedelta(days=int(d))).strftime("%Y-%m-%d")
                fname=f"{sym}-5m-{period}.zip"
                file="daily_repair/zip/"+key+"/"+fname
                jobs.append(dict(src=key,sym=sym,period=period,lo=int(288*d),hi=int(288*d+288),
                          n=int(need[288*d:288*d+288].sum()),url=BASE+f"daily/premiumIndexKlines/{sym}/5m/{fname}",file=file))
    df=pd.DataFrame(jobs)
    assert df.file.is_unique
    for key in SRC: (D/"zip"/key).mkdir(exist_ok=True,parents=True)
    df.to_csv(D/"plan.csv",index=False)
    print(df.groupby("src").n.agg(["sum","count"]),flush=True)
    return df

def request(f,n=32):
    start=time.monotonic()
    rows=[]
    with ThreadPoolExecutor(n) as w,(D/"progress.csv").open("w",encoding="utf8",newline="") as out:
        wr=csv.writer(out)
        for i,v in enumerate(as_completed([w.submit(fetch,r) for r in f.itertuples()]),1):
            rec=v.result()
            wr.writerow(rec)
            rows.append(rec)
            if i%250==0 or i==len(f):
                print(i,len(f),round(time.monotonic()-start,1),flush=True)
                out.flush()
    jobs=f.merge(pd.DataFrame(rows,columns=LOG),on="file",validate="one_to_one")
    jobs.to_csv(D/"manifest.csv",index=False)
    print(jobs.groupby("src").status.value_counts(),flush=True)
    assert jobs.status.isin(["ok","absent"]).all()

if __name__=="__main__" and "fetch" in sys.argv: request(planned())

def patch(key):
    sub,begin,end=SRC[key]
    origin=millis(begin)
    jobs=pd.read_csv(D/"manifest.csv")
    jobs=jobs[jobs.src.eq(key)]
    path=D/key
    path.mkdir(exist_ok=True)
    q=pd.read_csv(ROOT/f"{key}_panels.csv")
    grouping={sym:g for sym,g in jobs.groupby("sym")}
    records=[]
    reports=[]
    for row in q.itertuples():
        sym=row.sym
        parent=ROOT/key/(sym+".npy")
        assert sha(parent)==row.sha256
        original=np.load(parent)
        updated=original.copy()
        vol=np.load(V4/sub/parent.name,mmap_mode='r')[:,4]
        active=np.isfinite(vol)&(vol>0)
        if sym in grouping:
            for job in grouping[sym].itertuples():
                idx,v,audit=parse(job,origin)
                common=np.isfinite(original[idx])
                can=active[idx]&~common
                same=(original[idx][common]==v[common])
                # Inconsistent common data could indicate a revised vendor stream. Reject the patch for that day.
                if same.all(): updated[idx[can]]=v[can]
                records.append(dict(file=job.file,src=key,sym=sym,period=job.period,needed=job.n,
                                    added=int(can.sum()) if same.all() else 0,overlap=int(common.sum()),
                                    mismatched=int((~same).sum()),**audit))
        good=np.isfinite(updated)
        changed=good&~np.isfinite(original)
        assert active[changed].all()
        np.testing.assert_array_equal(updated[~changed],original[~changed])
        out=path/parent.name
        if not out.exists():
            with out.open("xb") as h: np.save(h,updated,allow_pickle=False)
        np.testing.assert_array_equal(np.load(out),updated)
        reports.append(dict(src=key,sym=sym,original=row.sha256,sha256=sha(out),added=int(changed.sum()),
                        before=row.active_known,after=int((active&good).sum()),active=row.active,
                        missing=int((active&~good).sum())))
    df=pd.DataFrame(records).fillna(0)
    df.to_csv(D/f"{key}_coverage.csv",index=False)
    panel=pd.DataFrame(reports)
    panel.to_csv(D/f"{key}_panels.csv",index=False)
    assert panel.added.sum()==df.added.sum()
    print(key,df.select_dtypes("number").sum(),panel.select_dtypes("number").sum(),flush=True)

if __name__=="__main__" and "build" in sys.argv:
    for key in SRC:
        patch(key)