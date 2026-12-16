"""Independent csv and timestamp verification. Re-read archive checksums and immutable aligned files."""
from source import Path,ROOT,SRC,V4,sha,csv,zipfile,hashlib,io,np,pd,sys,ThreadPoolExecutor,time
from verify_vendor import sample,LIST
import datetime as dt
import math,json
from collections import Counter
from xml.etree import ElementTree as ET

def read_one(row):
    key=row.src
    sub,begin,end=SRC[key]
    origin=int(dt.datetime.fromisoformat(begin).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
    stamp=int(dt.datetime.fromisoformat(row.period+("-01" if len(row.period)==7 else "")).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
    assert stamp==origin+row.lo*300000
    p=ROOT/row.file
    with zipfile.ZipFile(p) as f, f.open(f.namelist()[0]) as stream:
        lines=[line for line in csv.reader(io.TextIOWrapper(stream,encoding="utf8")) if line[0]!="open_time"]
    freq=Counter(int(a[0]) for a in lines)
    actual=np.load(ROOT/key/(row.sym+".npy"),mmap_mode="r")[row.lo:row.hi]
    test=np.full(len(actual),np.nan,dtype=np.float32)
    for line in lines:
        t=int(line[0])
        j,m=divmod(t-stamp,300000)
        if not(0<=j<len(actual) and m==0 and int(line[6])+1==t+300000 and freq[t]==1):
            continue
        o,h,l,c=map(float,line[1:5])
        if all(math.isfinite(v) for v in (o,h,l,c)) and l<=c<=h and l<=o<=h:
            test[j]=c
    np.testing.assert_array_equal(actual,test)
    proof=ROOT/"proof"/(p.name+".CHECKSUM")
    expected,file=proof.read_text(encoding="utf8").split()
    assert expected.lower()==sha(p)==row.sha256
    assert file.lstrip("*")==p.name
    return [p.name,len(lines),int(np.isfinite(test).sum())]

def check_missing(v):
    for r in v.itertuples():
        path=ROOT/r.src/(r.sym+".npy")
        arr=np.load(path,mmap_mode="r")
        assert np.isnan(arr[r.lo:r.hi]).all()
        target=r.url.split(".vision/",1)[-1]
        keys=[("object",target)]
        if len(r.period)==7:
            keys.append(("days",target[:-4].replace("/monthly/","/daily/")+"-"))
        for mode,expected in keys:
            ref=ET.fromstring((ROOT/"proof"/(Path(r.file).name+f".{mode}.xml")).read_bytes())
            assert ref.findtext('{*}Prefix')==expected and ref.findtext('{*}IsTruncated')=='false'
            assert not [z for z in ref.findall('{*}Contents/{*}Key') if z.text.endswith('.zip')]

def check_raw(r):
    payload=(ROOT/r.file).read_bytes()
    assert len(payload)==r.bytes and hashlib.sha256(payload).hexdigest()==r.sha256
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert z.testzip() is None
    return len(payload)
def check_panel(item):
    group,sym=item
    folder,a,b=SRC[group]
    expected=(dt.date.fromisoformat(b)-dt.date.fromisoformat(a)).days*288
    data=V4/folder/(sym+".npy")
    src=np.load(data,mmap_mode="r")
    assert src.shape==(expected,11)
    price=np.isfinite(src[:,4])&(src[:,4]>0)
    p=ROOT/group/(sym+".npy")
    arr=np.load(p,mmap_mode="r")
    assert arr.shape==(expected,) and arr.dtype==np.float32 and not np.isinf(arr).any()
    n=int(price.sum())
    active_known=int((price&np.isfinite(arr)).sum())
    return [group,sym,sha(data),sha(p),n,active_known,int(np.isfinite(arr).sum())]

def verify(key,raw):
    from align import logs
    prefix=ROOT/(key+"_")
    s=pd.read_csv(ROOT/"plan.csv")
    s=s[s.src.eq(key)].reset_index(drop=True)
    if (ROOT/"manifest.csv").exists():
        manifest=pd.read_csv(ROOT/"manifest.csv")
        m=manifest[manifest.src.eq(key)].reset_index(drop=True)
        pd.testing.assert_frame_equal(m[s.columns],s)
    else:
        m=s.merge(logs(),on="file",how="left",validate='one_to_one')
        m["bytes"]=m["bytes"].astype(int)
        m["attempts"]=m["attempts"].astype(int)
    assert m.status.isin(["ok","absent"]).all()
    coverage=pd.read_csv(ROOT/f"{key}_coverage.csv")
    assert set(coverage.file)==set(m.file)
    check_missing(m[m.status.eq("absent")])
    ok=m[m.status.eq("ok")]
    select=sample(ok)
    print("Vendor and CSV samples",key,len(select),flush=True)
    with ThreadPoolExecutor(3) as w:
        records=list(w.map(read_one,select.itertuples()))
        if raw:
            verified=sum(w.map(check_raw,ok.itertuples()))
            assert verified==ok.bytes.sum()
            print(key,"verified ZIP",len(ok),verified,flush=True)
        quality=pd.read_csv(V4/SRC[key][0]/"quality.csv")
        assert set(m.sym)==set(quality.sym)
        checks=pd.DataFrame(w.map(check_panel,[(key,s) for s in quality.sym]),columns=["src","sym","upstream","sha256","active","active_known","observed"])
    expected=pd.read_csv(ROOT/f"{key}_panels.csv")
    pd.testing.assert_frame_equal(expected[["src","sym","sha256","active","active_known","observed"]].sort_values("sym").reset_index(drop=True),
                                  checks[["src","sym","sha256","active","active_known","observed"]].sort_values("sym").reset_index(drop=True))
    assert (quality.sha256.values==checks.upstream.values).all()
    assert checks.active_known.sum()==coverage.active_known.sum()
    assert checks.active.sum()==m.n.sum()==coverage.active.sum()
    assert checks.observed.sum()==coverage.observed.sum()
    if raw:
        pd.DataFrame(records,columns=["name","raw_rows","accepted"]).to_csv(ROOT/f"{key}_sample.csv",index=False)
        checks.to_csv(ROOT/f"{key}_verification.csv",index=False)
    print(key,"coverage",len(checks),int(checks.active_known.sum()),int(checks.active.sum()),flush=True)
def package(seal=False):
    target=ROOT/"audit.sha256"
    items=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in {".py",".csv",".md",".json"} and p.name not in {"progress.csv","secondary.csv"}]
    items.extend((ROOT/"proof").glob("*"))
    items.extend([p for k in SRC for p in (ROOT/k).glob("*.npy")])
    overlay=ROOT/"daily_repair"
    items.extend(p for p in overlay.glob("*.csv") if p.name!="progress.csv")
    items.extend((overlay/"proof").glob("*.xml"))
    items.extend([p for k in SRC for p in (overlay/k).glob("*.npy")])
    lines="".join(sha(p)+" "+p.relative_to(ROOT).as_posix()+"\n" for p in sorted(items))
    if seal and not target.exists():
        with target.open("x",encoding="utf8",newline="\n") as h:
            h.write(lines)
    assert lines==target.read_text(encoding="utf8")
    print("Audit",len(items),sha(target))
if __name__=="__main__":
    if "--only-seal" not in sys.argv:
        for k in SRC:
            if not set(SRC).intersection(sys.argv) or k in sys.argv:
                verify(k,"--raw" in sys.argv)
    if not set(SRC).intersection(sys.argv):
        if "--raw" in sys.argv:
            import verify_overlay
            verify_overlay.verify()
        package("--seal" in sys.argv)