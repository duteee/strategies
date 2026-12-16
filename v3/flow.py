"""Reconstruct signed aggressive trade flow and trailing intrabar histories from archival K-lines."""
import concurrent.futures as cf
import io, zipfile, sys
import numpy as np
import pandas as pd
import pyarrow.csv as pc
from common import ROOT, V2, STORE, TAGS, DAY, BASE, history, digest
from ext.fetch import get
from supplement import path
from cohort import get as universe

T=24
D=8
DEC=ROOT/"flow_dec"
FIELDS=["open_time","quote_volume","count","taker_buy_quote_volume"]
SINGLE=["of5","of15","of60","of120","of_shift","ofi_z","flow_abs","buy_accel",
        "trade_z","ticket_z","pressure","absorption","volume_imbalance"]


def daily(pair):
    s,day=pair
    name=s+"-5m-"+day+".zip"
    target=DEC/name
    if not target.exists():
        url=f"https://data.binance.vision/data/futures/um/daily/klines/{s}/5m/{name}"
        body=get(url)
        if body is None:
            return s,day,"404"
        with zipfile.ZipFile(io.BytesIO(body)) as arc:
            assert arc.testzip() is None
        target.with_suffix(".part").write_bytes(body)
        target.with_suffix(".part").replace(target)
    return s,day,digest(target)


def fetch_dec():
    DEC.mkdir(exist_ok=True)
    x=pd.read_parquet(ROOT/"cohort.parquet")
    need=set()
    for s,t in x[x.date>=pd.Timestamp("2026-12-01")][["sym","t"]].itertuples(index=False):
        for d in {t//DAY,(t-T+1)//DAY}:
            stamp=BASE+pd.Timedelta(days=int(d))
            if stamp.month==12:
                need.add((s,stamp.strftime("%Y-%m-%d")))
    print("December archives",len(need),flush=True)
    with cf.ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(daily,sorted(need)))
    result=pd.DataFrame(rows,columns=["sym","day","sha256"])
    result.to_csv(DEC/"manifest.csv",index=False)
    print("Absent",(result.sha256=="404").sum(),flush=True)


def readzip(f,h):
    assert digest(f)==h,f
    with zipfile.ZipFile(f) as arc:
        buf=arc.read(arc.namelist()[0])
    a=pc.read_csv(io.BytesIO(buf),read_options=pc.ReadOptions(use_threads=False),
                  convert_options=pc.ConvertOptions(include_columns=FIELDS)).to_pandas(use_threads=False)
    assert not a.open_time.duplicated().any() and ((a.open_time%300000)==0).all(),f
    return a


def vectors(a,qv,ix):
    """All rows end at ix. Only the signal bar and its 23 predecessors are read."""
    ids=ix[:,None]-np.arange(T-1,-1,-1)
    q,n,b=qv[ids].transpose(2,0,1).astype(float)
    valid=np.isfinite(q)&(q>0)&(n>0)&(b>=0)&(b<=q*1.000001)
    ok=valid.all(axis=1)
    expected=a[ids,4].astype(float)
    assert np.isclose(q[ok],expected[ok],atol=.05,rtol=3e-5).all(), "Quote volume mismatch"
    q=np.where(valid,q,1.)
    n=np.where(valid,n,1.)
    b=np.where(valid,b,0.)
    c=a[ids,3].astype(float)
    high=a[ids,1].astype(float)
    low=a[ids,2].astype(float)
    op=a[ids,0].astype(float)
    ok&=np.isfinite(c).all(axis=1)&np.isfinite(a[ix-T,3])
    p0=a[ix-T,3:4].astype(float)
    ret=np.diff(np.log(np.column_stack([p0,c])),axis=1)
    imb=2*b/q-1
    ticket=np.log(q/n)
    lq=np.log(q)
    ln=np.log(n)
    def relative(x):
        prev=x[:,:-1]
        return (x[:,-1]-prev.mean(axis=1))/np.maximum(.1,prev.std(axis=1))
    def of(i,j=None):
        return 2*b[:,i:j].sum(1)/q[:,i:j].sum(1)-1
    value=of(-12)
    short=of(-3)
    ans=np.column_stack([of(-1),short,value,of(-24),short-of(-12,-3),relative(imb),np.abs(imb[:,-12:]).mean(1),
                         of(-1)-of(-4,-1),relative(ln),relative(ticket),value*ret[:,-12:].sum(1),
                         value-ret[:,-12:].sum(1)/np.maximum(np.std(ret,axis=1)*np.sqrt(12),.01),
                         (q[:,-12:]*np.abs(imb[:,-12:])).sum(1)/q[:,-12:].sum(1)])
    seq=np.stack([ret,np.log(high/low),np.log(c/op),imb,np.abs(imb),lq,ln,ticket],axis=-1)
    ans[~ok]=np.nan
    seq[~ok]=0
    assert np.isfinite(ans[ok]).all() and np.isfinite(seq).all()
    return ans.astype(np.float32),seq.astype(np.float16),ok


def build(tag):
    raw=universe(tag)
    src=history.panel(tag)
    s0=history.start(src)
    records=pd.read_csv(V2/f"data/{src}/inputs.csv")
    names=records[records.source=="5m"].groupby("sym")
    dec=pd.read_csv(DEC/"manifest.csv") if src=="test" else None
    f=np.full((len(raw),len(SINGLE)),np.nan,dtype=np.float32)
    active=np.zeros(len(raw),bool)
    seq=np.lib.format.open_memmap(STORE/(tag+"_seq.npy"),mode="w+",dtype="float16",shape=(len(raw),T,D))
    for num,(s,rows) in enumerate(raw.groupby("sym",observed=True).indices.items()):
        a=history.bars(src,s)
        qv=np.full((len(a),3),np.nan,dtype=np.float32)
        stack=[]
        t=raw.t.values[rows]-s0
        assert t.min()>=T
        months=set(history.date(np.r_[t,t-T+1]+s0).strftime("%Y-%m"))
        if s in names.groups:
            for r in names.get_group(s).itertuples():
                if r.period in months:
                    stack.append((path(s,r.period,"5m"),r.sha256))
        if dec is not None:
            for r in dec[(dec.sym==s)&(dec.sha256!="404")].itertuples():
                stack.append((DEC/f"{s}-5m-{r.day}.zip",r.sha256))
        for p,h in stack:
            d=readzip(p,h)
            j=(d.open_time.values-history.MS)//300000-s0
            good=(j>=0)&(j<len(a))
            assert not np.isfinite(qv[j[good],0]).any()
            qv[j[good]]=d.loc[good,FIELDS[1:]].to_numpy(np.float32)
        for begin in range(0,len(t),4096):
            part=slice(begin,begin+4096)
            row=rows[part]
            f[row],seq[row],active[row]=vectors(a,qv,t[part])
        if num%100==0:
            print(tag,num,flush=True)
    seq.flush()
    result=pd.concat([raw[["sym","t"]],pd.DataFrame(f,columns=SINGLE)],axis=1)
    result["flow_ok"]=active
    result.to_parquet(STORE/(tag+"_flow.parquet"),index=False)
    print("Flow",tag,len(raw),active.sum(),flush=True)


if __name__=="__main__":
    for tag in sys.argv[1:] or ["fetch",*TAGS]:
        fetch_dec() if tag=="fetch" else build(tag)
