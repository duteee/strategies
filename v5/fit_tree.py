"""Expanding time splits and fixed tree/sequence decomposition of the two tails."""
from context import *
from dataset import META,keys
import learn
import lightgbm as lgb
FOLDS=learn.FOLDS
LABELS={"Direct":"直接预测上涨","Split":"分步判断","Early":"提前两类","Confirm":"确认后三类",
        "Probe":"放量起步","Press":"买盘受阻","Large":"极端上涨概率","Upside":"上行幅度优势",
        "Survive":"避开止损","Relative":"相对市场","Temporal":"时序卷积","Mix":"两模型平均"}
REGIMES={"Early":[3,4],"Confirm":[0,1,2],"Probe":[3],"Press":[4]}
PRED=["v","d","q","u","l","s","b","rv","rd","nv","nd"]

def input_columns(frame):
    return [k for k in frame if k not in {"sym","t","px","stage"}]

def training_fills(a):
    enough=np.isfinite(a).any(axis=0)
    med=np.zeros(a.shape[1],np.float32)
    med[enough]=np.nanmedian(a[:,enough],axis=0)
    return med

def fill(a,med):
    return np.where(np.isfinite(a),a,med).astype("float32")

def binary(train,y,predict,name,folder,record,small=False):
    y=np.asarray(y,dtype=np.int8)
    size=len(y)
    pos=int(y.sum())
    assert size==len(train) and np.isin(y,[0,1]).all()
    count=min(pos,size-pos)
    rec=dict(n=size,positive=pos)
    if count<12 or size<80:
        value=(pos+.5)/(size+1)
        rec["constant"]=value
        p=np.full(len(predict),value)
    else:
        model=lgb.train(dict(objective="binary",num_leaves=6 if small else 10,
              min_data_in_leaf=min(140,max(25,size//45)),max_bin=63,learning_rate=.055,
              lambda_l2=12.,num_threads=4,seed=SEED,deterministic=True,force_col_wise=True,verbosity=-1),
              lgb.Dataset(train,label=y),num_boost_round=48 if small else 72)
        model.save_model(str(folder/(name+".txt")))
        p=model.predict(predict,num_threads=4)
    record[name]=rec
    return p

def tree_heads(train,y,z,folder,small=False):
    stats={}
    pred={}
    r=y.ret.to_numpy()
    assert np.isfinite(r).all()
    extreme=np.abs(r)>=.20
    up=r>=.20
    down=r<=-.20
    def head(k,condition,target):
        pred[k]=binary(train[condition],target[condition],z,k,folder,stats,small)
    head("v",np.ones(len(r),bool),extreme)
    head("d",extreme,up)
    if not small:
        head("q",np.ones(len(r),bool),up)
        head("u",up,r>=.50)
        head("l",down,r<=-.50)
        head("s",up,y.stopped.values==0)
        head("b",~up,y.stopped.values==1)
        rel=y.relative.values
        head("rv",np.isfinite(rel),np.abs(rel)>=.20)
        head("rd",np.isfinite(rel)&(np.abs(rel)>=.20),rel>=.20)
    return pd.DataFrame(pred),stats


def ranking(p,key):
    v=p.v.to_numpy()
    d=p.d.to_numpy()
    if key=="Direct":
        return None,p.q.to_numpy()
    if key=="Large":
        return v,v*d*p.u.to_numpy()
    if key=="Upside":
        return v,v*(d*(.20+.30*p.u.values)-(1-d)*(.20+.30*p.l.values))
    if key=="Survive":
        good=v*d*p.s.values
        stop=v*d*(1-p.s.values)+(1-v*d)*p.b.values
        return v,.20*good-.15*stop
    if key=="Relative":
        v=p.rv.values
        d=p.rd.values
    if key=="Temporal":
        v=p.nv.values
        d=p.nd.values
    if key=="Mix":
        v=(v+p.nv.values)/2
        d=(d+p.nd.values)/2
    return v,v*(2*d-1)


def assign(p,first,models=LABELS):
    thresholds={}
    for key in models:
        v,score=ranking(p,key)
        in_pool=p.stage.isin(REGIMES.get(key,range(5))).to_numpy(copy=True)
        cal=(p.t.values<first)&(p.sym.values!=CASE)&in_pool
        assert np.isfinite(score).all()
        if not cal.any():
            raise RuntimeError("Empty calibration: "+key)
        floor=None
        if v is not None:
            floor=float(np.median(v[cal]))
            in_pool&=v>=floor
        cut=max(0.,float(np.quantile(score[cal&in_pool],.90)))
        thresholds[key]=dict(calibration=int(cal.sum()),eligible=int((cal&in_pool).sum()),floor=floor,cut=cut)
        p[key]=np.where(in_pool&(score>cut),score,0.)
    return thresholds


def chronological(x,labels,fold):
    src,left,right,tag=FOLDS[fold]
    l=tick(left)
    r=tick(right)
    split=l-60*DAY
    max_t=split-2*DAY-3
    assert not labels.sym.eq(CASE).any()
    pd.testing.assert_frame_equal(x.iloc[:len(labels)][keys],labels[keys],check_exact=True)
    keep=(labels.t<=max_t)
    ix=np.flatnonzero(keep&labels.ret.notna())
    assert labels.t.iloc[ix].max()+DAY+3<=split-DAY
    future=np.flatnonzero((x.t>=split)&(x.t<r))
    assert not x.sym.iloc[future].eq(CASE).any() or fold=="frozen"
    return ix,future,dict(fold=fold,source=src,window=tag,first=l,last=r,split=split,
              last_label=int(labels.t.iloc[ix].max()+DAY+3),training=len(ix),
              incomplete=int((keep&labels.ret.isna()).sum()))


def fit_fold(x,labels,seq,fold,root):
    import temporal
    folder=root/fold
    folder.mkdir(parents=True,exist_ok=True)
    cols=input_columns(x)
    assert len(cols)==92
    ix,j,design=chronological(x,labels,fold)
    a=x.iloc[ix][cols].to_numpy(dtype="float32")
    med=training_fills(a)
    np.save(folder/"fill.npy",med)
    train=fill(a,med)
    y=labels.iloc[ix]
    live=x.iloc[j].reset_index(drop=True)
    z=fill(live[cols].to_numpy(dtype="float32"),med)
    p,meta=tree_heads(train,y,z,folder)
    p[["nv","nd"]]=temporal.forecast(seq[ix],train,seq[j],z,y.ret.to_numpy(),folder)
    frame=pd.concat([live[META],p],axis=1)
    frame["fold"]=fold
    th=assign(frame,design["first"])
    cal=frame.t<design["first"]
    assert not frame.loc[cal,"sym"].eq(CASE).any()
    frame[~cal].to_parquet(folder/"prediction.parquet",index=False)
    frame[cal].to_parquet(folder/"calibration.parquet",index=False)
    design.update(cols=cols,models=meta,thresholds=th,n_cal=int(cal.sum()),n_predict=int((~cal).sum()))
    (folder/"design.json").write_text(json.dumps(design,indent=2,allow_nan=False),encoding="utf-8")
    print(fold,len(ix),meta["v"]["positive"],meta["d"]["positive"],int((~cal).sum()),flush=True)


def fit(src,root=FIT):
    x=pd.read_parquet(HOME/f"{src}_x.parquet")
    y=pd.read_parquet(HOME/f"{src}_dev.parquet")
    seq=np.load(HOME/f"{src}_seq.npy",mmap_mode="r")
    assert seq.shape==(len(x),24,11) and np.isfinite(seq).all()
    for fold,spec in FOLDS.items():
        if spec[0]==src:
            fit_fold(x,y,seq,fold,root)

def forecast(tag,root=FIT):
    ref="test" if tag in ("early","qlib","case") else tag
    x=pd.concat([pd.read_parquet(root/k/"prediction.parquet") for k,v in FOLDS.items() if v[3]==ref],ignore_index=True)
    l,r=WINS[tag]
    x=x.loc[x.sym.eq(CASE).eq(tag=="case")&x.t.between(l,r-1)].reset_index(drop=True)
    assert x.t.is_monotonic_increasing and not x.duplicated(keys).any()
    return x

if __name__=="__main__":
    check(HOME/"method.sha256")
    for src in sys.argv[1:]:
        assert src in {"history","recent"}
        fit(src)
