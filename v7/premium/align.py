"""Map each independent premium-index archive to the exact opening tick of its V4 panel."""
from source import ROOT,SRC,V4,STEP,sha,ThreadPoolExecutor,io,csv,time,zipfile,hashlib,pd,np,sys
import pyarrow as pa
import pyarrow.csv as pc
import argparse,os
LOG=["file","status","bytes","sha256","attempts"]
FIELDS=[0,1,2,3,4,6]
TYPES={f"f{j}":pa.int64() if j in (0,6) else pa.float64() for j in FIELDS}

def millis(a):
    return pd.Timestamp(a,tz="UTC").value//1000000

def decode(payload):
    header=payload.startswith(b"open_time,")
    if header:
        assert payload.splitlines()[0].split(b",")[:7]==[b"open_time",b"open",b"high",b"low",b"close",b"volume",b"close_time"]
    t=pc.read_csv(io.BytesIO(payload),
                  read_options=pc.ReadOptions(use_threads=False,autogenerate_column_names=True,skip_rows=int(header),block_size=2**21),
                  convert_options=pc.ConvertOptions(include_columns=list(TYPES),column_types=TYPES,
                                                     null_values=["","NA","NaN","null","NULL","nan"]))
    assert t.num_rows and not t["f0"].null_count and not t["f6"].null_count
    return (t[f"f{k}"].to_numpy() for k in FIELDS)

def validate(payload,origin,lo,hi):
    tick,o,h,l,c,stop=decode(payload)
    assert len(tick)<4*(hi-lo) and len(tick)>0
    mapped=(tick-origin)//STEP
    valid=(mapped>=lo)&(mapped<hi)&((tick-origin)%STEP==0)
    clock=(stop-tick==STEP-1)
    finite=np.isfinite(c)&np.isfinite(o)&np.isfinite(h)&np.isfinite(l)
    finite&=np.maximum(np.abs(h),np.abs(l))<=np.finfo(np.float32).max
    ohlc=(h>=np.maximum(o,c))&(l<=np.minimum(o,c))
    count=np.bincount(mapped[valid]-lo,minlength=hi-lo)
    unique=valid.copy()
    unique[valid]&=count[mapped[valid]-lo]==1
    accepted=unique&clock&finite&ohlc
    x=mapped[accepted]
    y=c[accepted].astype(np.float32)
    audit={"rows":len(tick),"header":int(payload.startswith(b"open_time,")),
           "bad_open":int((~valid).sum()),"bad_close_time":int((~clock).sum()),
           "unsorted":int((np.diff(tick)<0).sum()),"duplicate":int((valid&~unique).sum()),
           "nonfinite":int((~finite).sum()),"violations":int((finite&~ohlc).sum()),
           "observed":len(x),"zeros":int((y==0).sum())}
    return x,y,audit

def parse(e,origin):
    if e.status!="ok":
        if e.status!="absent":
            raise RuntimeError(e.file+" "+str(e.status))
        return np.empty(0,dtype=np.int64),np.empty(0,dtype=np.float32),dict(rows=0,observed=0)
    p=ROOT/e.file
    z=p.read_bytes()
    if len(z)!=int(e.bytes) or hashlib.sha256(z).hexdigest()!=e.sha256:
        raise RuntimeError("Fingerprint mismatch: "+e.file)
    with zipfile.ZipFile(io.BytesIO(z)) as f:
        assert len(f.namelist())==1
        assert f.namelist()[0]==p.with_suffix(".csv").name
        payload=f.read(f.namelist()[0])
    return validate(payload,origin,e.lo,e.hi)

def logs():
    paths=[ROOT/"secondary.csv",ROOT/"progress.csv",ROOT/"retries.csv"]
    def read(p):
        df=pd.read_csv(p,names=LOG,na_filter=False,dtype=str)
        return df[df.attempts.str.fullmatch("[0-5]")].copy()
    return pd.concat([read(p) for p in paths if p.exists() and p.stat().st_size]).drop_duplicates("file",keep="last")

def align(item):
    key,sym,jobs,root=item
    sub,begin,end=SRC[key]
    origin=millis(begin)
    length=(millis(end)-origin)//STEP
    parent=np.load(V4/sub/(sym+".npy"),mmap_mode="r")
    assert parent.shape==(length,11)
    price=np.isfinite(parent[:,4])&(parent[:,4]>0)
    out=np.full(length,np.nan,dtype=np.float32)
    records=[]
    for row in jobs.itertuples():
        idx,v,audit=parse(row,origin)
        assert np.isnan(out[idx]).all() and np.isfinite(v).all()
        out[idx]=v
        valid=int(price[idx].sum())
        assert int(price[row.lo:row.hi].sum())==row.n and valid<=row.n
        audit.update(src=key,sym=sym,period=row.period,file=row.file,active=row.n,
                     active_known=valid,active_missing=int(row.n-valid))
        records.append(audit)
    good=np.isfinite(out)
    assert good.sum()==sum(d["observed"] for d in records)
    fn=root/key/(sym+".npy")
    tmp=fn.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.save(stream,out,allow_pickle=False)
    if fn.exists():
        if sha(tmp)!=sha(fn):
            raise RuntimeError("Refusing to replace existing panel "+str(fn))
        tmp.unlink()
    else:
        tmp.replace(fn)
    stats=dict(src=key,sym=sym,files=len(jobs),available=int(jobs.status.eq("ok").sum()),active=int(price.sum()),
               observed=int(good.sum()),active_known=int((good&price).sum()),active_missing=int((~good&price).sum()),
               sha256=sha(fn))
    return stats,records

def launch(view,workers):
    root=ROOT
    start=time.monotonic()
    f=pd.read_csv(ROOT/"plan.csv")
    if view!="both":
        f=f[f.src.eq(view)]
    f=f.merge(logs(),on="file",how="left",validate="one_to_one")
    unknown=f[~f.status.isin(["ok","absent"])]
    if len(unknown):
        raise RuntimeError(f"{len(unknown)} archives unresolved, including "+str(unknown.file.head(3).to_list()))
    for key,g in f.groupby("src"):
        (root/key).mkdir(exist_ok=True)
        stats=[]
        audit=[]
        items=[(key,sym,h,root) for sym,h in g.groupby("sym",sort=False)]
        with ThreadPoolExecutor(workers) as pool:
            for n,(s,d) in enumerate(pool.map(align,items),1):
                stats.append(s)
                audit.extend(d)
                if n%100==0 or n==len(items):
                    print(key,n,len(items),round(time.monotonic()-start,1),flush=True)
        df=pd.DataFrame(audit).fillna(0)
        for k in df:
            if k not in ("src","sym","period","file"):
                df[k]=df[k].astype("int64")
        df.to_csv(root/f"{key}_coverage.csv",index=False)
        v=pd.DataFrame(stats)
        v.to_csv(root/f"{key}_panels.csv",index=False)
        print(df.select_dtypes("number").sum(),flush=True)
        print("coverage",key,"rows",len(df),"symbols",len(v),"known",v.active_known.sum(),"/",v.active.sum(),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("view",choices=["history","recent","both"])
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    launch(args.view,args.workers)