"""Expanding calendar training for V2. No training calls in final evaluation."""
import sys
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from data import DATA, OUT, DAY, CASE, RATE, VW, MARK, WINDOWS, bars, start, date, tick
from features import FEATURES
from rules import HORIZONS, population

MODEL = OUT/"model"
PARAMS=dict(objective="regression_l1",learning_rate=.055,num_leaves=12,min_data_in_leaf=500,
            num_threads=4,deterministic=True,force_col_wise=True,seed=20261215,
            lambda_l2=10.,max_bin=63,verbosity=-1)
ROUNDS = 70


def sample(tag):
    x=population(tag)
    return x[(x.t+1)%6==0].reset_index(drop=True)


def labels(x,tag,h):
    """Forecast fixed-horizon long gross + realized carry / ex-ante volatility.
    The deployable symmetric risk exit is evaluated separately by the ledger.
    """
    y=np.full(len(x),np.nan)
    left,right=WINDOWS[tag]
    assert tag in ("init","train","valid") and not x.sym.eq(CASE).any()
    for sym,ix in x.groupby("sym",observed=True).indices.items():
        a=bars(tag,sym)
        keep=ix[x.t.values[ix]+2+h<right]
        i=x.t.values[keep]+2-start(tag)
        j=i+h
        assert (i>=0).all() and (j<len(a)).all()
        price=a[:,VW].astype(float)
        rate=np.asarray(a[:,RATE],float)*a[:,MARK]
        carry=np.cumsum(np.nan_to_num(rate))
        flag=(~np.isfinite(a[:,3]))|(a[:,4]<=0)|(np.isfinite(a[:,RATE]) & ~(a[:,MARK]>0))
        gaps=np.cumsum(flag.astype("int32"))
        good=np.isfinite(price[i])&np.isfinite(price[j])&(gaps[j]==gaps[i])
        # A period without a funding print for more than nine hours cannot supply a reliable target.
        posted=np.isfinite(a[:,RATE])
        age=np.arange(len(a))-np.maximum.accumulate(np.where(posted,np.arange(len(a)),-9999))
        missing=np.cumsum(age>108)
        good&=missing[j]==missing[i]
        target=(price[j]-price[i]-carry[j]+carry[i])/price[i]
        risk=np.maximum(.025,x.vol288.values[keep]*np.sqrt(h/DAY))
        y[keep[good]]=np.clip(target[good]/risk[good],-2,2)
    return y


def prepare(tag):
    x=sample(tag)
    for h in HORIZONS:
        x[f"y{h}"]=labels(x,tag,h)
    x.to_parquet(DATA/tag/"labelled.parquet",index=False)


def fit():
    MODEL.mkdir(exist_ok=True,parents=True)
    samples=[]
    for tag in ("init","train","valid"):
        prepare(tag)
        x=pd.read_parquet(DATA/tag/"labelled.parquet")
        x["panel"]=tag
        samples.append(x)
    z=pd.concat(samples,ignore_index=True)
    target=z[z.panel=="valid"].copy()
    assert not z.sym.eq(CASE).any()
    logs=[]
    X=z[FEATURES].to_numpy(dtype="float32")
    imp=[]
    cuts={}
    for h in HORIZONS:
        target[f"pred{h}"]=np.nan
        target[f"cut{h}"]=np.nan
        label=z[f"y{h}"].to_numpy()
        for dt in pd.date_range("2025-07-01","2026-01-01",freq="MS"):
            t=tick(dt)
            upto=tick(dt+pd.offsets.MonthBegin(1))
            valid=(target.t>=t)&(target.t<upto)
            legal=z.t.values+h+2<t-DAY
            ix=np.flatnonzero(legal&np.isfinite(label))
            assert len(ix)>10000 and z.t.values[ix].max()+2+h<t-DAY
            train=lgb.Dataset(X[ix],label=label[ix],feature_name=FEATURES)
            model=lgb.train(PARAMS,train,num_boost_round=ROUNDS)
            pred=model.predict(X[ix],num_threads=4)
            cap=max(.025,float(np.quantile(np.abs(pred),.85)))
            if valid.any():
                target.loc[valid,f"pred{h}"]=model.predict(X[target.index[valid]],num_threads=4)
                target.loc[valid,f"cut{h}"]=cap
            else:
                assert dt==pd.Timestamp("2026-01-01")
                cuts[str(h)]=cap
                model.save_model(str(MODEL/f"frozen{h}.txt"))
            logs.append(dict(h=h,validation=str(dt.date()),n=len(ix),unlabelled=int(legal.sum()-len(ix)),
                             label_end=str(date(z.t.values[ix].max()+3+h)),predictions=int(valid.sum()),cut=cap))
            for key,gain in zip(FEATURES,model.feature_importance("gain")):
                imp.append((h,str(dt.date()),key,float(gain)))
            print(logs[-1],flush=True)
    assert target[["pred144","pred288","cut144","cut288"]].notna().all().all()
    target.drop(columns=["y144","y288"]).to_parquet(MODEL/"predictions.parquet",index=False)
    pd.DataFrame(logs).to_csv(MODEL/"folds.csv",index=False)
    pd.DataFrame(imp,columns=["h","month","feature","gain"]).to_csv(MODEL/"importance.csv",index=False)
    (MODEL/"cuts.json").write_text(json.dumps(cuts,indent=2),encoding="utf-8")


def forecast(x):
    f=x[(x.t+1)%6==0].copy().reset_index(drop=True)
    cuts=json.loads((MODEL/"cuts.json").read_text(encoding="utf-8"))
    for h in HORIZONS:
        model=lgb.Booster(model_file=str(MODEL/f"frozen{h}.txt"))
        assert model.feature_name()==FEATURES
        f[f"pred{h}"]=model.predict(f[FEATURES],num_threads=4) if len(f) else np.nan
        f[f"cut{h}"]=cuts[str(h)]
    return f


if __name__=="__main__":
    fit()
