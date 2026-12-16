"""Independent reconstruction of V5 order-book timestamps and fields from raw public archives."""
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import TextIOWrapper
import json
from math import isfinite, log, log1p, nan
from pathlib import Path
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "v3" / "depth"
ORIGIN = datetime(2024,7,1,tzinfo=timezone.utc)
FIELDS = """d_bid1 d_ask1 d_imb1 d_imb5 d_bid_frac d_ask_frac d_slope
d_bid_chg5 d_ask_chg5 d_imb_chg5 d_bid_chg15 d_ask_chg15 d_imb_chg15""".split()


def digest(p):
    with p.open("rb") as f:
        h=sha256()
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
        return h.hexdigest()


def sample(z):
    x = pd.read_parquet(HERE.parent/"events.parquet",columns=["sym","t","stage"])
    dates = [str((ORIGIN+timedelta(minutes=int(k)*5)).date()) for k in x.t]
    tokens = [int.from_bytes(sha256((s+d).encode("utf-8")).digest(),"big")
              for s,d in zip(x.sym,dates)]
    use = [(tok % 10 == 0) or s=="FIGHTUSDT" for tok,s in zip(tokens,x.sym)]
    chosen = x.loc[use].reset_index(drop=True)
    assert len(x)==302965 and len(chosen)==30321 and not chosen.duplicated(["sym","t"]).any()
    pd.testing.assert_frame_equal(chosen[["sym","t"]], z[["sym","t"]])
    assert not z.loc[z.sym.eq("FIGHTUSDT")].empty
    return chosen


def direct_day(file,expected_day,clock):
    """Read requested time bands with a plain CSV parser independent of the vector pipeline."""
    levels=defaultdict(dict)
    dup=set()
    ends={int(value) for value in clock}
    target_minutes=set()
    for end in ends:
        for ts in range(end-240000,end,60000):
            target_minutes.add(datetime.fromtimestamp(ts/1000,timezone.utc).strftime("%Y-%m-%d %H:%M"))
    with ZipFile(file) as z:
        with TextIOWrapper(z.open(z.namelist()[0]),encoding="utf-8-sig") as stream:
            reader=csv.reader(stream)
            assert next(reader)==["timestamp","percentage","depth","notional"]
            for stamp,level,base,quote in reader:
                if stamp[:16].replace("T"," ") not in target_minutes:
                    continue
                pct=float(level)
                if pct not in {-5,-1,1,5}:
                    continue
                ts=datetime.fromisoformat(stamp)
                if ts.tzinfo is None:
                    ts=ts.replace(tzinfo=timezone.utc)
                if str(ts.astimezone(timezone.utc).date())!=expected_day:
                    continue
                ms=round(ts.timestamp()*1000)
                if pct in levels[ms]:
                    dup.add(ms)
                levels[ms][pct]=float(base),float(quote)
    valid={}
    for ms,book in levels.items():
        if ms in dup or len(book)!=4:
            continue
        pairs=list(book.values())
        if not all(isfinite(q) and isfinite(v) and q>=0 and v>=0 and (q==0)==(v==0)
                   for q,v in pairs):
            continue
        if any(book[sign][k]>book[sign*5][k] for k in (0,1) for sign in (-1,1)):
            continue
        if book[-1][1]+book[1][1]<=0:
            continue
        if any(book[-k][0] and book[k][0] and
               book[-k][1]/book[-k][0] > book[k][1]/book[k][0]*1.000001 for k in (1,5)):
            continue
        valid[ms]=[book[k][1] for k in (-1,1,-5,5)]
    out={}
    for end in ends:
        choices=[m for m in valid if end-120000<=m<=end-60000]
        if choices:
            m=max(choices)
            earlier=[j for j in valid if m-120000<=j<m]
            code=sum(1<<i for i,pct in enumerate((-1,1,-5,5))
                     if not any(levels[m][pct]!=levels[j][pct] for j in earlier)) if earlier else 16
            out[end]=(m,code,(m,*valid[m]) if code==0 else None)
    return out


def oracle_fields(now,five,fifteen):
    if not now:
        return [nan]*len(FIELDS)
    _,b,a,b5,a5=now
    current=(b-a)/(b+a)
    out=[b,a,current,(b5-a5)/(b5+a5),b/b5 if b5 else nan,a/a5 if a5 else nan,
         log((b5+a5)/(b+a),5)]
    for old in (five,fifteen):
        if not old:
            out.extend([nan]*3)
        else:
            _,ob,oa,*_=old
            out.extend([log1p(b)-log1p(ob),log1p(a)-log1p(oa),current-(ob-oa)/(ob+oa)])
    return out


def spotcheck(x,clocks,manifest):
    chosen=[]
    need=defaultdict(set)
    for idx,(s,k) in enumerate(zip(x.sym,x.t)):
        key="V5-raw-check|"+s+"|"+str(k)
        pick=int(sha256(key.encode()).hexdigest(),16)
        flagged=any(pd.notna(clocks.at[idx,c]) and clocks.at[idx,c]>0
                    for c in ("flag","flag5","flag15"))
        if s!="FIGHTUSDT" and pick%257 and (k%288>=3 or pick%31) and (not flagged or pick%7):
            continue
        endpoints=[]
        for m in (0,5,15):
            point=ORIGIN+timedelta(minutes=(int(k)+1)*5-m)
            end=round(point.timestamp()*1000)
            day=str((point-timedelta(seconds=60)).date())
            endpoints.append((s,day,end))
            need[(s,day)].add(end)
        chosen.append((idx,endpoints))
    captures={}
    nfiles=0
    for (s,day),ends in need.items():
        r=manifest[(s,day)]
        if r.status!="ok":
            continue
        nfiles+=1
        for end,v in direct_day(HERE/r.path,day,ends).items():
            captures[(s,day,end)]=v
    checked=0
    for idx,lookups in chosen:
        raw=[captures.get(key) for key in lookups]
        for suffix,check in zip(("","5","15"),raw):
            source_time=clocks.at[idx,"raw_asof"+suffix]
            source_flag=clocks.at[idx,"flag"+suffix]
            if check is None:
                assert pd.isna(source_time) and pd.isna(source_flag)
            else:
                assert (source_time,source_flag)==check[:2]
        obs=[r[2] if r else None for r in raw]
        for col,ref in zip(("d_asof","asof5","asof15"),obs):
            t=clocks.at[idx,col]
            if ref is None:
                assert pd.isna(t),(idx,col,t)
            else:
                assert t==ref[0],(idx,col,t,ref[0])
                checked+=1
        np.testing.assert_allclose(x.loc[idx,FIELDS].to_numpy(dtype=float),oracle_fields(*obs),
                                   rtol=1e-11,atol=1e-12,equal_nan=True)
    return dict(raw_checks=len(chosen),raw_files=nfiles,verified_clock_values=checked)


def validate_status(rows):
    published=pd.read_csv(HERE/"publisher.csv",keep_default_na=False)
    checked={(r.sym,r.day):r.publisher_sha256 for r in published.itertuples()}
    assert len(checked)==len(published)
    first=pd.read_csv(HERE/"first_dates.csv",keep_default_na=False)
    actual={}
    for r in first.itertuples():
        p=HERE/"index"/"first"/(r.sym+".xml")
        assert digest(p)==r.index_sha256
        xml=ElementTree.fromstring(p.read_bytes())
        keys=xml.findall(".//{*}Key")
        day=keys[0].text[-14:-4] if keys else ""
        assert day==r.first_day
        actual[r.sym]=day
    for pair,r in rows.items():
        if r.status=="ok":
            p=(HERE/r.path).resolve()
            assert p.parent in ((HERE/"zip").resolve(),(OLD/"zip").resolve())
            assert p.stat().st_size==r.bytes
            if "--rehash" in sys.argv:
                assert digest(p)==r.sha256
            if pair in checked:
                assert checked[pair]==r.sha256
            if r.sym=="FIGHTUSDT":
                assert pair in checked
        elif r.status=="not_archived":
            p=HERE/"index"/"missing"/(f"{r.sym}-bookDepth-{r.day}.zip.xml")
            assert digest(p)==r.proof_hash
            tree=ElementTree.fromstring(p.read_bytes())
            assert tree.findtext("{*}IsTruncated")=="false"
            assert tree.findtext("{*}Prefix") not in [k.text for k in tree.findall(".//{*}Key")]
        else:
            assert r.status in ("before_first","no_directory")
            start=actual[r.sym]
            assert (not start and r.status=="no_directory") or (r.day<start and r.status=="before_first")
    assert set(checked).issubset(rows)
    return dict(s3_first=len(actual),verified_publisher=len(checked))


def compare_v3(x,clocks):
    fields=["sym","t","depth_utc","depth_ok","bid1","ask1","imb1","imb5","dimb1"]
    old=pd.read_parquet(OLD/"aligned.parquet",columns=fields)
    joint=x.assign(raw_asof=clocks.raw_asof).merge(old,on=["sym","t"],how="inner",validate="one_to_one")
    assert len(joint)>0
    assert np.array_equal(joint.raw_asof.notna(),joint.depth_ok)
    before=joint.loc[joint.depth_ok]
    active=joint.loc[joint.d_ok]
    actual=before.depth_utc.to_numpy(dtype="datetime64[ms]").astype(np.int64)
    np.testing.assert_array_equal(before.raw_asof.to_numpy(dtype=np.int64),actual)
    for lhs,rhs in [("d_bid1","bid1"),("d_ask1","ask1"),("d_imb1","imb1"),
                    ("d_imb5","imb5"),("d_imb_chg5","dimb1")]:
        compare=active[active[lhs].notna()]
        np.testing.assert_allclose(compare[lhs],compare[rhs],rtol=1e-11,atol=1e-12,equal_nan=True)
    return dict(overlap_v3=len(joint),overlap_v3_raw=len(before),overlap_v3_present=len(active))


def verify():
    x=pd.read_parquet(HERE/"features.parquet")
    clocks=pd.read_parquet(HERE/"clocks.parquet")
    z=sample(x)
    pd.testing.assert_frame_equal(clocks[["sym","t","stage"]],z)
    assert list(x)==["sym","t","d_asof","d_ok",*FIELDS]
    assert np.array_equal(x.d_ok,x.d_asof.notna())
    assert x.d_asof.equals(clocks.d_asof)
    assert x.loc[~x.d_ok,FIELDS].isna().all().all()
    assert np.isfinite(x.loc[x.d_ok,FIELDS[:4]].values).all()
    assert x.loc[x.d_ok,["d_imb1","d_imb5"]].abs().le(1.).all().all()
    assert (x.d_slope.dropna()>=0.).all()
    for name in ("d_bid_frac","d_ask_frac"):
        assert x[name].dropna().between(0,1).all()
    assert not np.isinf(x[FIELDS].values).any()
    end=round(ORIGIN.timestamp()*1000)+(x.t+1)*300000
    assert np.array_equal(end,clocks.decision_ms)
    for m,col in [(0,"d_asof"),(5,"asof5"),(15,"asof15")]:
        suffix=str(m) if m else ""
        raw=clocks["raw_asof"+suffix]
        flag=clocks["flag"+suffix]
        assert raw.notna().equals(flag.notna())
        assert flag.dropna().between(0,16).all()
        assert clocks[col].equals(raw.where(flag==0))
        age=(end-m*60000-raw).dropna()
        assert age.between(60000,120000).all()
        if m:
            ok=x.d_ok & clocks[col].notna()
            for prefix in ["d_bid_chg","d_ask_chg","d_imb_chg"]:
                assert (x[prefix+str(m)].notna()==ok).all()
    manifest=pd.read_csv(HERE/"manifest.csv",keep_default_na=False)
    rows={(r.sym,r.day):r for r in manifest.itertuples()}
    assert len(rows)==len(manifest)
    need={}
    for s,t in zip(z.sym,z.t):
        direct=ORIGIN+timedelta(minutes=int(t)*5)
        need[(s,str(direct.date()))]="event"
        need.setdefault((s,str((direct-timedelta(minutes=15)).date())),"prior")
    assert {k:r.purpose for k,r in rows.items()}==need
    assert not x.loc[x.t<((date(2023,1,1)-ORIGIN.date()).days*288),"d_ok"].any()
    ages=(end-x.d_asof).dropna().to_numpy(dtype=float)/1000
    report=dict(rows=len(x),ok=int(x.d_ok.sum()),complete=int(x[FIELDS].notna().all(axis=1).sum()),
                age_s=[float(q) for q in np.quantile(ages,[0,.5,1])],
                with5=int(x.d_bid_chg5.notna().sum()),with15=int(x.d_bid_chg15.notna().sum()),
                case_rows=int(x.sym.eq("FIGHTUSDT").sum()),
                case_ok=int(x.loc[x.sym.eq("FIGHTUSDT"),"d_ok"].sum()))
    report.update(validate_status(rows))
    report.update(spotcheck(x,clocks,rows))
    report.update(compare_v3(x,clocks))
    for suffix in ("","5","15"):
        f=clocks["flag"+suffix]
        report["screen"+suffix]=dict(available=int(f.notna().sum()),ok=int(f.eq(0).sum()),
            stale=int(f.between(1,15).sum()),no_history=int(f.eq(16).sum()))
    report["files"]=dict(Counter(r.origin for r in rows.values()))
    report["status"]=dict(Counter(r.status for r in rows.values()))
    report["features_sha256"]=digest(HERE/"features.parquet")
    print(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify()
