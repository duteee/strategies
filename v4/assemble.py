"""Join locked V2 prices to original taker amounts. No signal or forward outcome is evaluated here."""
import io,zipfile
from concurrent.futures import ThreadPoolExecutor
import pyarrow.csv as pc
from base import *
from supplement import path
from ext.fetch import get,BASE

DEC=ROOT/"dec"
DEC.mkdir(exist_ok=True)
LAST=tick("2026-12-01")

def required(sym):
    # Superset of every December decision plus 24 prior hours of flow.
    a=old.bars("test",sym)[LAST-old.start("test")-DAY:]
    hi=pd.Series(a[:,H]).rolling(DAY,min_periods=1).max().to_numpy()
    lo=pd.Series(a[:,L]).rolling(DAY,min_periods=1).min().to_numpy()
    hour=pd.Series(a[:,Q]).rolling(12,min_periods=1).sum().to_numpy()
    j=np.flatnonzero((hi/lo>1.095)&(hour>=990000)&(a[:,Q]>=49000))
    use={k for k in np.r_[j//DAY-1,j//DAY-2] if k>=0}
    return [(sym,date(int(k)*DAY+LAST).strftime("%Y-%m-%d")) for k in sorted(use)]


def grab(pair):
    sym,d=pair
    file=f"{sym}-5m-{d}.zip"
    un=DEC/file
    cache=V3/"flow_dec"/file
    if cache.is_file():
        un=cache
    if not un.is_file():
        body=get(BASE+f"data/futures/um/daily/klines/{sym}/5m/{file}")
        if body is None:
            return sym,d,"404",""
        with zipfile.ZipFile(io.BytesIO(body)) as a:
            assert a.testzip() is None and a.namelist()==[file[:-4]+'.csv']
        un.with_suffix(".tmp").write_bytes(body)
        un.with_suffix(".tmp").replace(un)
    return sym,d,digest(un),Path(os.path.relpath(un,ROOT)).as_posix()


def fetch():
    tasks=[]
    for sym in old.names("test"):
        tasks+=required(sym)
    print("Need",len(tasks),flush=True)
    rows=[]
    with ThreadPoolExecutor(6) as pool:
        for i,r in enumerate(pool.map(grab,tasks)):
            rows.append(r)
            if i%300==0:
                print(i,flush=True)
    pd.DataFrame(rows,columns=["sym","day","sha256","file"]).to_csv(DEC/"manifest.csv",index=False)

def convert(s):
    a=np.full((END["recent"],11),np.nan,dtype="<f4")
    for tag,(l,r) in old.PANELS.items():
        if s not in qualities[tag].index:
            continue
        p=V2/"data"/tag/(s+".npy")
        assert digest(p)==qualities[tag].loc[s,"sha256"]
        x=np.load(p,mmap_mode="r")
        a[l:r,:9]=x[l-old.start(tag):]
    compared=bad=0
    for file,h in files.get(s,[]):
        assert digest(file)==h,file
        with zipfile.ZipFile(file) as arc:
            buf=arc.read(arc.namelist()[0])
        cols=["open_time","quote_volume","taker_buy_quote_volume","count"]
        tbl=pc.read_csv(io.BytesIO(buf),read_options=pc.ReadOptions(use_threads=False),
            convert_options=pc.ConvertOptions(include_columns=cols)).to_pandas(use_threads=False)
        times=tbl.open_time.to_numpy(dtype='int64')
        assert np.all(np.diff(times)>0) and (times%300000==0).all()
        t=(times-old.MS)//300000
        pos=(t>=0)&(t<len(a))
        j=t[pos]
        v=tbl.loc[pos,cols[1:]].to_numpy(dtype=float)
        assert np.isfinite(v).all() and (v>=0).all() and (v[:,1]<=v[:,0]+.05).all(),file
        assert np.isnan(a[j,B]).all()
        same=np.isclose(v[:,0],a[j,Q],rtol=3e-5,atol=.05)
        compared+=np.isfinite(a[j,Q]).sum()
        bad+=np.sum(~same&np.isfinite(a[j,Q]))
        a[j[same],B:N+1]=v[same,1:]
    p=DIR["recent"]/(s+".npy")
    np.save(p,a)
    return (s,int((a[:,Q]>0).sum()),int((a[:,N]>0).sum()),int(compared),int(bad),digest(p))

def build():
    global files,qualities
    for ln in (V2/"evaluation.sha256").read_text(encoding="utf-8").splitlines():
        h,k=ln.split(" ",1)
        if k.startswith("data/") and k.endswith(("/inputs.csv","/quality.csv")):
            assert digest(V2/k)==h
    qualities={tag:pd.read_csv(V2/"data"/tag/"quality.csv").set_index("sym") for tag in old.PANELS}
    universe=sorted(set().union(*(set(x.index) for x in qualities.values()))-SHARED_EXCLUDE)
    inputs=pd.concat([pd.read_csv(V2/"data"/k/"inputs.csv") for k in old.PANELS])
    monthly=inputs.loc[(inputs.source=="5m") & (inputs.period>="2024-07")].drop_duplicates()
    assert not monthly.duplicated(["sym","period"]).any()
    files={}
    for r in monthly.itertuples():
        files.setdefault(r.sym,[]).append((path(r.sym,r.period,"5m"),r.sha256))
    extra=pd.read_csv(DEC/"manifest.csv")
    for r in extra[extra.sha256!="404"].itertuples():
        files.setdefault(r.sym,[]).append((ROOT/r.file,r.sha256))
    res=[]
    with ThreadPoolExecutor(4) as pool:
        for i,row in enumerate(pool.map(convert,universe)):
            if i%100==0:
                print(i,len(universe),flush=True)
            res.append(row)
    df=pd.DataFrame(res,columns="sym active active_flow compared different sha256".split())
    df.to_csv(DIR["recent"]/"quality.csv",index=False)
    print(len(df),df.iloc[:,1:-1].sum().to_dict())

if __name__=="__main__":
    if "--fetch" in sys.argv:
        fetch()
    build()
