"""Reproducible official checksum sampling and missing-object proofs."""
from source import *
from align import logs,LOG
from xml.etree import ElementTree as ET
LIST='https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
RAW=ROOT/"proof"
def get(endpoint,params=None):
    for i in range(5):
        try:
            resp=session().get(endpoint,params=params,timeout=(7,18))
            if resp.status_code in (418,429):
                time.sleep(max(15.,float(resp.headers.get("Retry-After",20))))
                continue
            resp.raise_for_status()
            return resp.content
        except requests.RequestException:
            if i==4:
                raise
            time.sleep(.5+i)
    raise RuntimeError("Retry limit exceeded")
def snap(p,endpoint,params=None):
    if not p.exists():
        data=get(endpoint,params)
        p.write_bytes(data)
    return p.read_bytes()

def sample(plan):
    key=plan.file.map(lambda k:int(hashlib.sha256(("V7-5m-"+k).encode()).hexdigest(),16))
    return plan[(key%200==0)|plan.sym.eq("FIGHTUSDT")]

def checksums(row):
    path=RAW/(Path(row.file).name+".CHECKSUM")
    data=snap(path,row.url+".CHECKSUM")
    h,fn=data.decode('utf8').strip().split(None,1)
    assert fn.lstrip("*")==Path(row.file).name
    assert h.lower()==row.sha256,row.file
    return dict(file=row.file,sha256=h.lower(),proof=path.relative_to(ROOT).as_posix(),proof_sha256=sha(path))
def absent(row):
    q=row.url.split(".vision/")[-1]
    e={}
    tasks=[("object",q)]
    if len(row.period)==7:
        tasks.append(("days",q[:-4].replace("/monthly/","/daily/")+"-"))
    for mode,p in tasks:
        out=RAW/(Path(row.file).name+f".{mode}.xml")
        params={"prefix":p}
        root=ET.fromstring(snap(out,LIST,params))
        assert root.findtext("{*}Prefix")==p
        assert root.findtext("{*}IsTruncated")=="false"
        z=[k.text for k in root.findall("{*}Contents/{*}Key") if k.text.endswith(".zip")]
        e[mode+"_prefix"]=p
        e[mode+"_found"]=len(z)
        e[mode+"_proof"]=out.relative_to(ROOT).as_posix()
        e[mode+"_proof_sha256"]=sha(out)
    return dict(file=row.file,**e)
def main(final):
    RAW.mkdir(exist_ok=True)
    f=pd.read_csv(ROOT/"plan.csv")
    s=sample(f)
    if final:
        f=pd.read_csv(ROOT/"manifest.csv")
        assert f.status.isin(["ok","absent"]).all()
        jobs=sample(f[f.status.eq("ok")])
    else:
        f=f.merge(logs(),on="file")
        jobs=f[f.file.isin(s.file)&f.status.eq("ok")]
    missing=f[f.status.eq("absent")]
    print("Archives to check",len(jobs),"absent",len(missing),flush=True)
    with ThreadPoolExecutor(6) as pool:
        m=pd.DataFrame(pool.map(absent,missing.itertuples()))
        if len(m):
            m.to_csv(ROOT/"missing.csv",index=False)
            print("Object index",m.object_found.sum(),"Fallback index",m.days_found.sum(),flush=True)
        c=pd.DataFrame(pool.map(checksums,jobs.itertuples()))
    c.to_csv(ROOT/"checksums.csv",index=False)
    print("Official checksums",len(c),flush=True)
if __name__=="__main__":
    main("--final" in sys.argv)