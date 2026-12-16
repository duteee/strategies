"""Exploratory discrimination check. Permute the number of hits, without reinterpreting it as cash."""
from common import *

PATH=OUT/"diagnostics"/"continuation"


def scenario(x,key,block):
    frame=x.copy()
    frame["bin"]=pd.cut(frame.vol288,[-np.inf,.15,.3,.6,np.inf],labels=False) if block else 0
    frame["hit"]=frame.outcome.ge(.2)
    frame["pick"]=frame[key]>frame[key+"_cut"]
    g=frame.groupby(["week","bin"],observed=True)
    grouped=g.agg(events=("hit","size"),hits=("hit","sum"),chosen=("pick","sum"))
    expected=grouped.hits/grouped.events
    wins=int((frame.pick&frame.hit).sum())
    frame["score"]=(frame.pick.astype(float)-g.pick.transform("mean"))*(frame.hit.astype(float)-g.hit.transform("mean"))
    money=frame.score.sum()
    diff=wins-(expected*grouped.chosen).sum()
    assert abs(diff-money)<1e-7
    rng=np.random.default_rng(SEED+883)
    roll=np.zeros(inference.N,dtype=int)
    for n,h,k in grouped.itertuples(index=False,name=None):
        if k and h:
            roll+=rng.hypergeometric(h,n-h,k,size=len(roll))
    return dict(key=key,control="week_vol" if block else "week",chosen=int(frame.pick.sum()),
                hits=wins,actual=wins/frame.pick.sum(),expected=(wins-diff)/frame.pick.sum(),
                lift=diff/frame.pick.sum(),strata=len(grouped),p_shuffle=(1+int((roll>=wins).sum()))/(len(roll)+1),
                p_weeks=inference.sign_p(frame.groupby("week").score.sum().values,SEED+884),
                p_coins=inference.sign_p(frame.groupby("sym").score.sum().values,SEED+885))


def main():
    verify(PATH/"predictions.sha256")
    tests=[]
    tails=[]
    for tag in ("valid","test","qlib"):
        frame=pd.read_csv(PATH/tag/"outcomes.csv")
        frame=frame[frame.outcome.notna()].copy()
        frame["week"]=(frame.t-WINS[tag][0])//(7*DAY)
        for key in ("logit","boost"):
            for block in (False,True):
                tests.append(dict(tag=tag,**scenario(frame,key,block)))
            z=pd.read_parquet(PATH/tag/f"{key}_trades.parquet")
            net=z.pnl.sort_values(ascending=False)
            d=pd.read_parquet(PATH/tag/f"{key}_5m.parquet")
            daily=ledger.daily(d)
            pos=np.sum(daily>0)
            tails.append(dict(tag=tag,key=key,net=net.sum(),drop1=net.iloc[1:].sum(),drop5=net.iloc[5:].sum(),
                         drop10=net.iloc[10:].sum(),positive_days=pos,positive_months=int((pd.Series(daily,
                         index=history.date(np.arange(*WINS[tag],DAY))).resample("ME").sum()>0).sum())))
    table=pd.DataFrame(tests)
    for field in ("p_shuffle","p_weeks","p_coins"):
        table[field+"_holm"]=inference.holm(table[field])
    table.to_csv(PATH/"specificity.csv",index=False)
    pd.DataFrame(tails).to_csv(PATH/"tails.csv",index=False)
    print(table[table.key=="boost"].round(5).to_string(index=False))


if __name__=="__main__":
    main()
