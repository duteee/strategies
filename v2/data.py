"""Half-open UTC panels and provenance. No exchange account, no back-fills across listings."""
from pathlib import Path
from hashlib import sha256
import json, sys, io, zipfile
from functools import lru_cache
import pandas as pd
import numpy as np
import pyarrow.csv as pc

from supplement import path, CACHE
from ext.exclusions import EXCLUDE

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT/"data", ROOT/"results"
BASE = pd.Timestamp("2024-07-01")
MS = BASE.value // 10**6
DAY, WARM = 288, 7*288
CASE = "FIGHTUSDT"
INSTR = ["BTCUSDT","ETHUSDT"]
O,H,L,C,Q,VW,LATE,RATE,MARK = range(9)


def tick(utc):
    return int((pd.Timestamp(utc)-BASE)//pd.Timedelta(minutes=5))


def date(k):
    return BASE+pd.to_timedelta(np.asarray(k,dtype='int64')*5, unit="min")


PANELS = {"init":(0,tick("2025-01-01")), "train":(tick("2025-01-01"), tick("2025-07-01")),
          "valid":(tick("2025-07-01"),tick("2026-01-01")),
          "test":(tick("2026-01-01"),tick("2026-12-14"))}
WINDOWS = {**PANELS, "early":(tick("2026-01-01"),tick("2026-09-01")),
           "qlib":(tick("2026-09-15"),tick("2026-12-14"))}
LOCAL = tick("2026-09-15")


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def panel(tag):
    return "test" if tag in ("early","qlib","case") else tag


def names(tag):
    return pd.read_csv(DATA/panel(tag)/"quality.csv").sym.tolist()


def start(tag):
    return max(0,PANELS[panel(tag)][0]-WARM)


@lru_cache(24)
def bars(tag, sym):
    return np.load(DATA/panel(tag)/(sym+".npy"),mmap_mode="r")


def read_table(p, digest, fields):
    body=p.read_bytes()
    assert sha256(body).hexdigest()==digest, p
    with zipfile.ZipFile(io.BytesIO(body)) as f:
        assert len(f.namelist())==1
        csv=f.read(f.namelist()[0])
    return pc.read_csv(io.BytesIO(csv),read_options=pc.ReadOptions(use_threads=False),
                       convert_options=pc.ConvertOptions(include_columns=fields)).to_pandas(use_threads=False)


def settlements(bins,values):
    # In observed duplicate bins one message has a zero rate, one is non-zero.
    # Reject any competing non-zero rates; never choose a more favorable one.
    bins=np.asarray(bins,dtype=np.int64)
    values=np.asarray(values,dtype=float)
    if len(np.unique(bins))!=len(bins):
        unique,inv=np.unique(bins,return_inverse=True)
        if np.bincount(inv,weights=values!=0).max()>1:
            raise ValueError("Multiple nonzero rates in one settlement bin")
        return unique,np.bincount(inv,weights=values)
    return bins,values


def build(tag):
    left,end=PANELS[tag]
    begin=start(tag)
    base=DATA/tag
    base.mkdir(parents=True,exist_ok=True)
    loc=pd.read_csv(ROOT/"local/snapshot.csv").set_index("sym")
    ext=pd.read_csv(ROOT/"ext/manifest.csv")
    inputs=[ext]
    if tag in ("valid","test"):
        manifest=ROOT/"supplement/manifest.csv"
        if tag=="valid" and not manifest.exists():
            manifest=ROOT/"supplement/valid.csv"
        inputs.append(pd.read_csv(manifest))
    files=pd.concat(inputs,ignore_index=True)
    files=files[(files.month>=date(begin).strftime("%Y-%m"))&(files.month<=date(end-1).strftime("%Y-%m"))]
    assert not files.sha256.eq("error").any()
    absent=files.loc[files.bytes<=0]
    assert absent.empty or absent.sha256.eq("404").all()
    absent.to_csv(base/"absent.csv",index=False)
    dec=pd.read_csv(ROOT/"december/manifest.csv").set_index("sym") if tag=="test" else None
    files=files[(~files.sym.isin(EXCLUDE)) & files.bytes.gt(0)].copy()
    assert not files.duplicated(["sym","month","field"]).any()
    assert not files.sha256.eq("error").any()
    tag_months=pd.date_range(date(begin).replace(day=1),date(end-1),freq="MS").strftime("%Y-%m")
    for mon in tag_months:
        if mon!="2026-12":
            assert len(files[(files.month==mon)&(files.field=="5m")])>=200,mon
    hist=files.groupby("sym").indices
    syms=sorted(set(hist)|(set(loc.index) if tag=="test" else set()))
    log=[]
    provenance=[]
    for n,s in enumerate(syms):
        if n%100==0:print(tag,n,"/",len(syms),flush=True)
        a=np.full((end-begin,9),np.nan,dtype="float32")
        for item in files.iloc[hist.get(s,[])].itertuples(index=False):
            p=path(s,item.month,item.field)
            provenance.append((s,item.month,item.field,item.sha256))
            if item.field=="5m":
                f=read_table(p,item.sha256,["open_time","open","high","low","close","quote_volume","volume"])
                assert (f.open_time%300000==0).all() and not f.open_time.duplicated().any(), p
                ix=((f.open_time.to_numpy()-MS)//300000)-begin
                keep=(ix>=0)&(ix<len(a))
                z=f.loc[keep,["open","high","low","close","quote_volume","volume"]].to_numpy(dtype=float)
                good=(np.isfinite(z).all(1)&(z[:,:4]>0).all(1)&(z[:,4:]>=0).all(1)
                      &(z[:,1]>=np.maximum(z[:,0],z[:,3]))&(z[:,2]<=np.minimum(z[:,0],z[:,3])))
                assert good.all(), p
                v=np.divide(z[:,4],z[:,5],out=np.full(len(z),np.nan),where=z[:,5]>0)
                assert not np.isfinite(a[ix[keep],O]).any(), p
                a[ix[keep],:5]=z[:,:5]
                a[ix[keep],VW]=v
            else:
                f=read_table(p,item.sha256,["calc_time","last_funding_rate"])
                ix,values=settlements((f.calc_time.to_numpy()-MS)//300000-begin, f.last_funding_rate)
                keep=(ix>=0)&(ix<len(a))
                assert len(np.unique(ix))==len(ix) and not np.isfinite(a[ix[keep],RATE]).any(), p
                a[ix[keep],RATE]=values[keep]
        compared=mismatch=qlib=fallback=0
        if tag=="test" and s in loc.index:
            f=ROOT/"local"/(s+".npy")
            assert sha(f)==loc.loc[s,"sha256"]
            provenance.append((s,"snapshot","qlib",loc.loc[s,"sha256"]))
            q=np.load(f)
            x=a[LOCAL-begin:]
            valid=np.isfinite(q[:,0])
            overlap=np.isfinite(x[:,0])&valid
            compared=int(overlap.sum())
            mismatch=int((~np.isclose(x[overlap,:4],q[overlap,:4],rtol=2e-6,atol=0)).any(1).sum())
            qlib=valid.sum()
            fallback=int((~valid & np.isfinite(x[:,0])).sum())
            x[valid,:7]=q[valid]
            f=CACHE/"funding"/(s+".json")
            provenance.append((s,"snapshot","rates",sha(f)))
            fund=json.loads(f.read_text(encoding="utf-8"))
            ix=[(int(o["fundingTime"])-MS)//300000-begin for o in fund]
            vals=[float(o["fundingRate"]) for o in fund]
            bins,values=settlements(ix,vals)
            unique_rates=dict(zip(bins,values))
            for event in fund:
                i=(int(event["fundingTime"])-MS)//300000-begin
                if LOCAL-begin<=i<len(a):
                    rate=float(event["fundingRate"])
                    if rate==0 and unique_rates[i]!=0:
                        continue
                    if np.isfinite(a[i,RATE]):
                        assert abs(a[i,RATE]-rate)<2e-7,(s,event,a[i,RATE])
                    a[i,RATE]=rate
                    if event.get("markPrice"):
                        a[i,MARK]=float(event["markPrice"])
        elif tag=="test":
            if s in dec.index:
                fp=ROOT/"december/bars"/(s+".csv")
                rp=ROOT/"december/funding"/(s+".json")
                assert sha(fp)==dec.loc[s,"bars_sha256"] and sha(rp)==dec.loc[s,"funding_sha256"]
                provenance.extend([(s,"2026-12","daily",sha(fp)),(s,"2026-12","api",sha(rp))])
                df=pd.read_csv(fp)
                if len(df):
                    ix=(df.open_time.values-MS)//300000-begin
                    assert not np.isfinite(a[ix,0]).any() and len(set(ix))==len(ix)
                    a[ix,:5]=df[["open","high","low","close","quote_volume"]]
                    a[ix,VW]=df.quote_volume/df.volume.where(df.volume>0)
                for event in json.loads(rp.read_text(encoding="utf-8")):
                    k=(int(event["fundingTime"])-MS)//300000-begin
                    assert 0<=k<len(a) and not np.isfinite(a[k,RATE])
                    a[k,RATE]=float(event["fundingRate"])
                    a[k,MARK]=float(event.get("markPrice") or 0.)
            fallback=int(np.isfinite(a[LOCAL-begin:,O]).sum())
        paid=np.flatnonzero(np.isfinite(a[:,RATE]))
        a[paid,MARK]=np.where(a[paid,MARK]>0,a[paid,MARK],a[paid,O])
        ix=np.flatnonzero(np.isfinite(a[:,C])&(a[:,Q]>0))
        if not len(ix):
            continue
        # Disallow a time-weighted fill when the reported mean is outside the traded range.
        bad=(a[:,VW]>a[:,H]*1.0001)|(a[:,VW]<a[:,L]*.9999)
        a[bad,VW]=np.nan
        target=base/(s+".npy")
        np.save(target,a)
        log.append((s,int(ix[0]+begin),int(ix[-1]+begin),len(ix),int(ix[-1]-ix[0]+1-len(ix)),
                    len(paid),int(bad.sum()),compared,mismatch,qlib,fallback,sha(target)))
    q=pd.DataFrame(log,columns="sym first last liquid gaps rates bad_vwap compared mismatch qlib public_fill sha256".split())
    q.to_csv(base/"quality.csv", index=False)
    pd.DataFrame(provenance,columns=["sym","period","source","sha256"]).to_csv(base/"inputs.csv",index=False)
    print(tag,len(q),q[["liquid","bad_vwap","compared","mismatch","qlib","public_fill"]].sum().to_dict())


if __name__=="__main__":
    for arg in sys.argv[1:]:
        build(arg)
