"""Verify the optional daily overlay against original CSVs and pre-overlay panels."""
from source import *
from supplement import D
from verify_vendor import LIST,ET,snap,checksums
PROOF=D/"proof"
def directory(job):
    (symbol,yearmonth),rows=job
    target=f"data/futures/um/daily/premiumIndexKlines/{symbol}/5m/{symbol}-5m-{yearmonth}-"
    p=PROOF/f"{symbol}-{yearmonth}.xml"
    doc=ET.fromstring(snap(p,LIST,{"prefix":target}))
    assert doc.findtext("{*}IsTruncated")=="false" and doc.findtext("{*}Prefix")==target
    names={z.text for z in doc.findall("{*}Contents/{*}Key")}
    miss={r.url.split(".vision/")[-1] for r in rows.itertuples()}
    assert not names.intersection(miss),sorted(names.intersection(miss))
    return dict(sym=symbol,month=yearmonth,requested=len(rows),prefix=target,proof=p.relative_to(ROOT).as_posix(),sha256=sha(p))

def proof():
    PROOF.mkdir(exist_ok=True)
    manifest=pd.read_csv(D/"manifest.csv")
    m=manifest[manifest.status.eq("absent")]
    ok=manifest[manifest.status.eq("ok")]
    g=m.groupby(["sym",m.period.str.slice(0,7)])
    take=ok.file.map(lambda x:int(hashlib.sha256(x.encode()).hexdigest(),16)%25==0)|ok.sym.eq("FIGHTUSDT")
    with ThreadPoolExecutor(8) as w:
        directories=pd.DataFrame(w.map(directory,list(g)))
        signatures=pd.DataFrame(w.map(checksums,ok[take].itertuples()))
    directories.to_csv(D/"absence.csv",index=False)
    signatures.to_csv(D/"checksums.csv",index=False)
    print("Proofs",len(directories),len(signatures),directories.requested.sum(),flush=True)

def verify():
    manifest=pd.read_csv(D/"manifest.csv")
    for k in SRC:
        panel=pd.read_csv(D/f"{k}_panels.csv")
        folder=V4/SRC[k][0]
        by={s:rows for s,rows in manifest[manifest.src.eq(k)].groupby("sym")}
        observed=0
        restored=0
        for p in panel.itertuples():
            file=f"{p.sym}.npy"
            assert p.sha256==sha(D/k/file)
            assert p.original==sha(ROOT/k/file)
            vol=np.load(folder/file,mmap_mode="r")[:,4]
            base=np.load(ROOT/k/file)
            update=np.load(D/k/file)
            live=(np.isfinite(vol)&(vol>0))
            expected=base.copy()
            if p.sym in by:
                for row in by[p.sym].itertuples():
                    if row.status=="absent":continue
                    assert row.status=="ok" and row.sha256==sha(ROOT/row.file)
                    start=int(pd.Timestamp(row.period,tz="UTC").timestamp()*1000)
                    assert row.lo==int((pd.Timestamp(row.period)-pd.Timestamp(SRC[k][1])).days*288)
                    assert row.hi==row.lo+288
                    seen=set()
                    with zipfile.ZipFile(ROOT/row.file) as z, z.open(z.namelist()[0]) as src:
                        for line in csv.reader(io.TextIOWrapper(src,encoding="utf8")):
                            if line[0]=="open_time":continue
                            elapsed,remain=divmod(int(line[0])-start,300000)
                            assert remain==0 and 0<=elapsed<288 and int(line[6])-int(line[0])==299999
                            t=row.lo+elapsed
                            assert t not in seen
                            seen.add(t)
                            y=np.float32(line[4])
                            assert np.isfinite(y)
                            observed+=1
                            if np.isfinite(base[t]):
                                assert base[t]==y
                            elif live[t]:
                                expected[t]=y
                                restored+=1
            np.testing.assert_array_equal(expected,update)
            assert int(np.isfinite(update[live]).sum())==p.after
        assert restored==panel.added.sum()
        print("Verified",k,observed,restored,flush=True)
if __name__=="__main__":
    if "--proof" in sys.argv: proof()
    verify()