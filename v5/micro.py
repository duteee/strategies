"""Chronological matched information comparison. Cannot qualify for the main study."""
from context import *
import dataset,fit_tree as ft,study,book,controls
from analysis_v5 import discrimination,labelled
RESULT=OUT/"micro"
MICRO=HOME/"micro.sha256"
NAMES=["Five","Minute","Interest","Depth","Together"]
SPEC=[("minute","m"),("position","o"),("depth","d")]
EXCEPT={"m_asof","m_n","d_asof","d_ok","o_asof","o_ok","o_px","o_oi","o_value"}
GROUPS=["sustained","build","cover","absorb","thin"]
TESTS=["huge","tilt","netlong"]


def usable_clock(x):
    end=b.old.MS+(x.t+1)*300000
    m=x.m_n.eq(15)
    o=x.o_ok.eq(True)
    d=x.d_ok.eq(True)
    assert x.m_n.between(0,15).all()
    assert x.m_asof[m].notna().all() and (x.m_asof[m]==end[m]).all()
    assert (x.m_asof.dropna()<=end[x.m_asof.notna()]).all()
    assert x.o_asof[o].notna().all() and (x.o_asof.dropna()==(end[x.o_asof.notna()]-600000)).all()
    assert x.d_asof[d].notna().all() and (end[d]-x.d_asof[d]).between(60000,120000).all()
    assert (x.o_oi15.notna()==o).all()
    return m&o&d


def input_data(dest):
    events=pd.read_parquet(HOME/"events.parquet")
    sample=events[submask(events)].reset_index(drop=True)
    assert len(sample)==30321
    x=sample.copy()
    extra={}
    for folder,prefix in SPEC:
        a=pd.read_parquet(HOME/folder/"features.parquet")
        pd.testing.assert_frame_equal(a[dataset.keys],sample[dataset.keys],check_dtype=False)
        cols=[k for k in a if k not in dataset.keys]
        assert all(k.startswith(prefix+"_") for k in cols)
        x=pd.concat([x,a[cols]],axis=1)
        extra[prefix]=[k for k in cols if k not in EXCEPT]
    assert len(extra["m"])==18 and len(extra["d"])==13
    ok=usable_clock(x)
    x["common"]=ok
    x["minute"]=x.m_n.eq(15)
    x["year"]=date(x.t).year
    x["case"]=x.sym==CASE
    x["top_position"]=x.o_top_pos.notna()
    coverage=x.groupby(["year","case"]).agg(events=("t","size"),assets=("sym","nunique"),minute=("minute","sum"),
               oi=("o_ok","sum"),top_pos=("top_position","sum"),book=("d_ok","sum"),common=("common","sum")).reset_index()
    coverage.to_csv(dest/"coverage.csv",index=False)
    rows=[]
    for (year,case),group in x.groupby(["year","case"]):
        for k in sum(extra.values(),[]):
            rows.append(dict(year=year,case=case,feature=k,known=int(group[k].notna().sum()),n=len(group),
                             common_n=group.common.sum(),common_known=group.loc[group.common,k].notna().sum()))
    pd.DataFrame(rows).to_csv(dest/"availability.csv",index=False)
    x.to_parquet(dest/"audit.parquet",index=False)
    matched=x.loc[ok,["sym","t","stage"]+sum(extra.values(),[])].copy()
    assert not np.isinf(matched[sum(extra.values(),[])].values).any()
    return matched,extra


def fit_all(data,extra,dest):
    fit=dest/"models"
    fit.mkdir(exist_ok=True)
    archive={}
    folds=[]
    for src in ("history","recent"):
        x=pd.read_parquet(HOME/f"{src}_x.parquet")
        cols=ft.input_columns(x)
        assert len(cols)==92
        f=x.merge(data,on=["sym","t","stage"],how="inner",validate="one_to_one")
        assert f.t.is_monotonic_increasing
        y=pd.read_parquet(HOME/f"{src}_dev.parquet")
        answers=f[dataset.keys].merge(y,how="inner",on=dataset.keys,validate="one_to_one")
        for fold,(source_name,first,last,tag) in ft.FOLDS.items():
            if source_name!=src:
                continue
            left=tick(first)
            right=tick(last)
            split=left-60*DAY
            ix=(answers.t+2*DAY+3<=split)&answers.ret.notna()
            n=int(ix.sum())
            tails=int(answers.ret[ix].abs().ge(.2).sum())
            nc=int(f.t.between(split,left-1).sum())
            done=n>=800 and tails>=40 and nc>=100
            folds.append(dict(fold=fold,tag=tag,training=n,tail=tails,calibration=nc,usable=done,
                 prediction=int((f.t.between(left,right-1)&f.sym.ne(CASE)).sum())))
            if not done:
                continue
            i,j,design=ft.chronological(f,answers,fold)
            assert len(i)==n
            training=f.iloc[i]
            target=answers.iloc[i]
            future=f.iloc[j].reset_index(drop=True)
            assert target.t.max()+2*DAY+3<=split
            families={"Five":[],"Minute":extra["m"],"Interest":extra["o"],"Depth":extra["d"],"Together":sum(extra.values(),[])}
            for key,add in families.items():
                folder=fit/fold/key
                folder.mkdir(exist_ok=True,parents=True)
                use=cols+add
                old=training[use].to_numpy(dtype="float32")
                med=ft.training_fills(old)
                np.save(folder/"fill.npy",med)
                train=ft.fill(old,med)
                z=ft.fill(future[use].to_numpy(dtype="float32"),med)
                p,heads=ft.tree_heads(train,target,z,folder,small=True)
                frame=pd.concat([future[dataset.META],p],axis=1)
                frame["fold"]=fold
                th=ft.assign(frame,left,models=[key])
                cfg=dict(**design,threshold=th[key],heads=heads,features=use)
                (folder/"design.json").write_text(json.dumps(cfg,indent=2,allow_nan=False),encoding="utf-8")
                frame.to_parquet(folder/"scores.parquet",index=False)
                archive.setdefault((key,tag),[]).append(frame[frame.t>=left])
            print("matched",fold,n,tails,nc,flush=True)
    schedule=pd.DataFrame(folds)
    for tag in ("valid","test","external"):
        item=schedule.loc[schedule.tag==tag,"usable"].to_numpy()
        assert (np.diff(item.astype(int))>=0).all(), "Interior gap requires a separate time window"
    schedule.to_csv(dest/"folds.csv",index=False)
    predictions={k:pd.concat(v,ignore_index=True) for k,v in archive.items()}
    for tag in set(t for k,t in archive):
        ref=predictions["Five",tag]
        for k in NAMES:
            p=predictions[k,tag]
            pd.testing.assert_frame_equal(p[dataset.keys],ref[dataset.keys])
            assert p.t.is_monotonic_increasing
    return predictions


def sign_both(x,values,seed):
    week=values.groupby((x.t.values-WINS["test"][0])//(7*DAY)).sum().values
    token=values.groupby(x.sym.values).sum().values
    p=b.inference.sign_p(week,seed)
    q=b.inference.sign_p(token,seed+1)
    return dict(p_week=p,p_asset=q,raw=max(p,q))


def mechanisms(tag,x,start):
    x=x[x.sym.ne(CASE)&x.t.ge(start)&x.t.lt(WINS[tag][1])].copy()
    y=labelled(tag,x)
    y=y[y.ret.notna()].copy()
    y["week"]=(y.t-WINS[tag][0])//(7*DAY)
    y["bin"]=pd.cut(y.vol288,[-np.inf,.15,.3,.6,np.inf],labels=False)
    y["huge"]=y.ret.ge(.5).astype(float)
    y["tilt"]=y.ret.ge(.2).astype(float)-y.ret.le(-.2).astype(float)
    buying=y.m_imb15.ge(.08)&y.m_buy_share.ge(.60)
    flags={"sustained":buying,"build":buying&y.o_px15.gt(0)&y.o_oi15.ge(.01),
           "cover":buying&y.o_px15.gt(0)&y.o_oi15.le(-.01),
           "absorb":y.m_imb15.ge(.12)&y.r3.abs().le(.004)&y.d_ask_chg5.ge(0),
           "thin":y.d_ask_chg15.le(np.log(.8))&y.m_imb15.ge(.08)}
    masks={"sustained":["m_imb15","m_buy_share"],"build":["m_imb15","m_buy_share","o_px15","o_oi15"],
           "cover":["m_imb15","m_buy_share","o_px15","o_oi15"],"absorb":["m_imb15","r3","d_ask_chg5"],
           "thin":["d_ask_chg15","m_imb15"]}
    results=[]
    for g in GROUPS:
        df=y.dropna(subset=masks[g]).copy()
        df["flag"]=flags[g].loc[df.index].astype(float)
        prior=int(df.flag.sum())
        average=df.groupby(["week","stage","bin"])[TESTS+["flag"]].transform("mean")
        use=average.flag.between(0.,1.,inclusive="neither")
        f=df.loc[use]
        mean=average.loc[use]
        chosen=f.flag.eq(1)
        for n,name in enumerate(TESTS):
            stat=(f[name]-mean[name])*(f.flag-mean.flag)
            value=f.loc[chosen,name].mean()
            ref=mean.loc[chosen,name].mean()
            count=int(chosen.sum())
            rec=dict(tag=tag,group=g,target=name,n=len(df),potential=prior,support=len(f),chosen=count,
                     events_without_support=prior-count,selected=value,reference=ref,delta=value-ref)
            if count:
                np.testing.assert_allclose(stat.sum()/count,value-ref,atol=1e-9)
            if tag=="test":
                rec.update(sign_both(f,stat,SEED+380+4*n) if count>=20 else dict(raw=1.))
            results.append(rec)
    return results

def evaluate(data,preds,dest):
    results=[]
    metrics=[]
    changes=[]
    effects=[]
    marks=controls.suspected_windows()
    five=pd.concat([pd.read_parquet(HOME/f"{src}_x.parquet",columns=["sym","t","r3","vol288"])
                    for src in ("history","recent")],ignore_index=True)
    mech=data.merge(five,on=["sym","t"],how="left",validate="one_to_one")
    for tag in ("external","valid","test"):
        if ("Five",tag) not in preds:
            continue
        left,right=WINS[tag]
        f0=preds["Five",tag]
        first=min(tick(ft.FOLDS[k][1]) for k in f0.fold.unique())
        assert first>=left
        if tag in ("test","external"):
            fx=pd.read_csv(OUT/f"{tag}_factors.csv",index_col=0,parse_dates=True)
        daily={}
        losses={}
        for name in NAMES:
            p=preds[name,tag]
            part=p[p.sym.ne(CASE)].reset_index(drop=True)
            if tag=="test":
                case=p[p.sym.eq(CASE)]
                case.to_parquet(dest/(name+"_case.parquet"),index=False)
            assert (first-left)%DAY==0 and (tag=="external" or first==left)
            # Remove all dates predating the first eligible historical fold, including for HAC and week anchoring.
            from unittest.mock import patch
            with patch.dict(WINS,{tag:(first,right)}):
                row,z,c=book.run(part,name,tag,dest)
                row["since"]=str(date(first).date())
                if tag!="valid":
                    factors=fx.iloc[(first-left)//DAY:]
                    assert factors.index[0]==date(first)
                    daily[name]=study.risk_stats(row,z,c,tag,factors,marks)
                else:
                    daily[name]=b.ledger.daily(c)
            results.append(row)
            y=labelled(tag,part)
            y=y[y.ret.notna()].reset_index(drop=True)
            if name=="Five":
                common=y.copy()
            else:
                pd.testing.assert_frame_equal(common[dataset.keys],y[dataset.keys])
            rec=discrimination(tag,name,y,y.v.values,y.d.values)
            rec["entry"]=int(y[name].gt(0).sum())
            metrics.append(rec)
            losses[name]=(y.ret.ge(.20).astype(float)-y.v*y.d)**2
        if tag=="test":
            for j,name in enumerate(NAMES[1:]):
                net=daily[name]-daily["Five"]
                lo,hi=b.inference.circular_ci(net,seed=SEED+320+j)
                p=b.inference.sign_p(b.ledger.weeks(net),SEED+340+j)
                changes.append(dict(key=name,metric="net",improvement=net.sum(),p_week=p,raw=p,lo=lo,hi=hi))
                val=losses["Five"]-losses[name]
                changes.append(dict(key=name,metric="brier",improvement=val.mean(),**sign_both(common,val,SEED+350+j*2)))
        effects.extend(mechanisms(tag,mech,first))
    tab=pd.DataFrame(results)
    for tag in ("external","test"):
        chosen=tab.tag.eq(tag)
        if chosen.any():
            tab.loc[chosen,"holm"]=b.inference.holm(tab.loc[chosen,"raw"])
    tab["eligible"]=False
    tab.to_csv(dest/"accounts.csv",index=False)
    pd.DataFrame(metrics).to_csv(dest/"metrics.csv",index=False)
    inc=pd.DataFrame(changes)
    assert len(inc)==8
    inc["holm"]=b.inference.holm(inc.raw)
    inc.to_csv(dest/"increment.csv",index=False)
    tests=pd.DataFrame(effects)
    selected=tests.tag.eq("test")
    assert selected.sum()==15
    tests.loc[selected,"holm"]=b.inference.holm(tests.loc[selected,"raw"])
    tests.to_csv(dest/"mechanisms.csv",index=False)


def seal_spec():
    assert digest(HOME/"micro_plan.md")== (HOME/"micro_plan.sha256").read_text().strip().lower()
    assert not (RESULT/"accounts.csv").exists()
    files=[HOME/f for f in ("micro_plan.md","micro_plan.sha256","micro.py","analysis_v5.py","fit_tree.py","study.py",
             "protocol.md","method.sha256","predictions.sha256","history_full.parquet","recent_full.parquet")]
    files.extend(HOME/folder/"features.parquet" for folder,_ in SPEC)
    lock(MICRO,files)


def run(dest=RESULT,repeat=False):
    check(MICRO)
    check(study.METHOD)
    dest.mkdir(parents=True,exist_ok=True)
    data,extra=input_data(dest)
    scores=fit_all(data,extra,dest)
    # All scores are written before opening held-out labels or account replay.
    evaluate(data,scores,dest)
    print("Matched comparisons complete",len(data),flush=True)

if __name__=="__main__":
    if "lock" in sys.argv:
        seal_spec()
    if "run" in sys.argv:
        run()
