"""Point-in-time joins, feature families, and strictly separate realized development labels."""
import sys
from common import *
from cohort import get as universe
from features import FEATURES
from flow import SINGLE

OI=("oi_15m oi_1h oi_4h oi_turnover top_pos top_pos_15m top_pos_1h top_pos_4h "
    "top_acc top_acc_15m top_acc_1h top_acc_4h all_acc all_acc_15m all_acc_1h all_acc_4h "
    "top_gap crowd_gap joint_drop oi_ok").split()
CROSS="x_basis x_z12 x_z288 x_lead12 x_vol12 x_share12 x_lagcorr x_byret12 x_coverage".split()
BOOK="bid1 ask1 bid5 ask5 imb1 imb5 dimb1 dimb5 dlog_bid1 dlog_ask1 dlog_bid5 dlog_ask5".split()
PRICE=list(FEATURES)
TAPE=PRICE+SINGLE+["flow_ok"]
BASIC=TAPE+OI
FULL=BASIC+CROSS[:-1]
METAS=["t","sym","px","amount","idx"]
COLUMNS={"P":PRICE,"T":TAPE,"I":BASIC,"X":FULL,"R":FULL,"N":FULL,"Q":FULL,
         "D0":FULL,"D1":FULL+BOOK}
NAMES={"P":"量价基线","T":"加主动成交","I":"加持仓与拥挤度","X":"加跨所信息",
       "R":"岭回归","N":"时间卷积网络","Q":"离线拟合 Q","D0":"盘口子样本对照","D1":"加盘口深度",
       "A":"增仓上涨","B":"减仓上涨","C":"急跌减仓回补","L":"跨所价差回归"}
FOLDS={"jul":(history.tick("2025-07-01"),history.tick("2025-10-01")),
       "oct":(history.tick("2025-10-01"),history.tick("2026-01-01")),
       "frozen":WINS["test"]}
SOURCES=("init","train","valid")
CUTOFF=95


def make_labels(tag,x):
    """Only development observations are labeled. Execution is an entirely separate path."""
    assert tag in SOURCES and CASE not in set(x.sym)
    src=history.panel(tag)
    offset=history.start(src)
    aout=np.full((len(x),4),np.nan,dtype="float32")
    for s,loc in x.groupby("sym",observed=True).indices.items():
        a=history.bars(src,s)
        ids=x.t.values[loc]+2-offset
        bad=(~np.isfinite(a[:,history.C])) | ~(a[:,history.Q]>0)
        post=np.isfinite(a[:,history.RATE])
        bad|=post&~(a[:,history.MARK]>0)
        ar=np.arange(len(a))
        age=ar-np.maximum.accumulate(np.where(post,ar,-9999))
        gaps=np.cumsum(bad|(age>108))
        flow=np.cumsum(np.nan_to_num(a[:,history.RATE].astype(float)*a[:,history.MARK]))
        v=a[:,history.VW].astype(float)
        for p,h in enumerate((12,HOLD)):
            mask=(ids+h<len(a))
            i=ids[mask]
            j=i+h
            ok=np.isfinite(v[i])&np.isfinite(v[j])&(gaps[i]==gaps[j])
            i,j=i[ok],j[ok]
            idx=loc[mask][ok]
            aout[idx,p]=(v[j]-v[i]-(flow[j]-flow[i]))/v[i]
            aout[idx,p+2]=v[j]/v[i]
    return pd.DataFrame(aout,columns=["y1","y4","ratio1","ratio4"])


def base(tag):
    x=universe(tag)
    keys=pd.read_parquet(ROOT/"cohort.parquet",filters=[("tag","=",tag)],columns=["sym","t"])
    flow=pd.read_parquet(STORE/f"{tag}_flow.parquet")
    for y in (keys,flow):
        np.testing.assert_array_equal(x.sym.astype(str),y.sym.astype(str))
        np.testing.assert_array_equal(x.t,y.t)
    z=x[["sym","t","px","amount"]+PRICE].copy()
    z["idx"]=np.arange(len(z),dtype="int32")
    for key in SINGLE+["flow_ok"]:
        z[key]=flow[key].values
    z.to_parquet(STORE/f"{tag}_base.parquet",index=False)
    if tag in SOURCES:
        lab=make_labels(tag,z)
        lab.to_parquet(STORE/f"{tag}_labels.parquet",index=False)
        print(tag,len(lab),lab.isna().sum().to_dict(),flush=True)


def from_source(src,tag,keys,cols=None,fragment=False):
    folder=ROOT/src
    p=folder/(tag+".parquet") if fragment and (folder/(tag+".parquet")).is_file() else folder/"aligned.parquet"
    filters=None if p.name!= "aligned.parquet" else [("t",">=",int(keys.t.min())),("t","<=",int(keys.t.max()))]
    y=pd.read_parquet(p,columns=cols,filters=filters)
    y["sym"]=y.sym.astype(str)
    assert not y.duplicated(["sym","t"]).any(),src
    out=keys.merge(y,how="left",on=["sym","t"],sort=False,validate="1:1")
    assert len(out)==len(keys) and np.array_equal(keys.t,out.t)
    return out


def enrich(tag,src):
    keys=pd.read_parquet(STORE/f"{tag}_base.parquet",columns=["sym","t"])
    keys["sym"]=keys.sym.astype(str)
    if src=="interest":
        z=from_source(src,tag,keys,fragment=True)
        patchname="extra4h_dev" if tag in SOURCES else "extra4h"
        patch=pd.read_parquet(ROOT/"interest"/(patchname+".parquet"))
        aligned_patch=keys.merge(patch,how="left",on=["sym","t"],validate="1:1",sort=False,indicator=True)
        use=aligned_patch._merge.eq("both")
        assert np.array_equal(keys.t,aligned_patch.t)
        assert use.sum()==dict(init=1281,train=2131,valid=3126,test=5601,case=0)[tag]
        assert ((keys.t[use]%DAY>=13)&(keys.t[use]%DAY<49)).all()
        for field in ("oi_4h","top_acc_4h","top_pos_4h","all_acc_4h"):
            assert z.loc[use,field].isna().all()
            z[field]=z[field].fillna(aligned_patch[field])
        valid=z.oi_tick.notna()
        assert (z.loc[valid,"oi_tick"]==z.loc[valid,"t"]-1).all()
        recent=pd.read_parquet(STORE/f"{tag}_base.parquet",columns=["hour_amt","r12"])
        z["oi_ok"]=valid & (z.oi>0) & z.oi_1h.notna()
        z["oi_turnover"]=np.log(z.oi_value.where(z.oi_value>0)/recent.hour_amt)
        z["top_gap"]=np.log(z.top_pos.where(z.top_pos>0)/z.top_acc.where(z.top_acc>0))
        z["crowd_gap"]=np.log(z.top_pos.where(z.top_pos>0)/z.all_acc.where(z.all_acc>0))
        z["joint_drop"]=np.maximum(-z.oi_1h,0)*recent.r12
        cols=OI
    elif src=="cross":
        z=from_source(src,tag,keys,cols=["sym","t"]+CROSS)
        z["x_coverage"]=z.x_coverage.fillna(0)
        assert (z.loc[z.x_coverage==0,CROSS[:-1]].isna().all().all())
        cols=CROSS
    elif src=="depth":
        z=from_source(src,tag,keys)
        ok=z.depth_age_s.between(60,120)&z.depth_ok.eq(True)&z[BOOK].notna().all(axis=1)
        for k in ["bid1","bid5","ask1","ask5"]:
            z[k]=np.log1p(z[k])
        z["use_book"]=ok
        cols=BOOK+["use_book"]
    else:
        raise KeyError(src)
    f=z[cols].astype("float32").replace([np.inf,-np.inf],np.nan)
    f.to_parquet(STORE/f"{tag}_{src}.parquet",index=False)
    print(tag,src,len(z),f.count().min(),flush=True)


def read(tag,types=("interest","cross","depth"),learn=False):
    x=pd.read_parquet(STORE/f"{tag}_base.parquet")
    pieces=[x]
    for s in types:
        y=pd.read_parquet(STORE/f"{tag}_{s}.parquet")
        assert len(y)==len(x)
        pieces.append(y)
    if learn:
        assert tag in SOURCES
        pieces.append(pd.read_parquet(STORE/f"{tag}_labels.parquet"))
    return pd.concat(pieces,axis=1)


def aligned(tag):
    x=read(tag)
    assert len(x) and (x.sym.eq(CASE)==(tag=="case")).all()
    assert x.t.is_monotonic_increasing and np.array_equal(x.idx,np.arange(len(x)))
    assert set(FULL+BOOK).issubset(x.columns)
    return x


def train_frame():
    frames=[]
    for tag in SOURCES:
        x=read(tag,learn=True)
        x=x[(x.t+1)%3==0].copy()
        x["tag"]=tag
        frames.append(x)
    z=pd.concat(frames,ignore_index=True)
    assert not z.sym.eq(CASE).any() and z.t.max()<WINS["test"][0]
    return z


if __name__=="__main__":
    mode=sys.argv[1]
    for tag in sys.argv[2:] or TAGS:
        if mode=="base":
            base(tag)
        else:
            enrich(tag,mode)
