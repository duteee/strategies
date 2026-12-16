"""After seeing the main results. Does the tail screen distinguish upward moves from volatility?
No extra signal, position or strategy admission is generated here.
"""
from base import *

D=OUT/"diagnostics"
MASK={"E":[0,1],"F":[0,1,2],"G":[0,1,2],"I":[0],"J":[1,2]}


def assess(tag):
    x=pd.read_parquet(D/f"{tag}_labels.parquet")
    x=x[x.ret.notna()].copy()
    x["week"]=(x.t-WINS[tag][0])//(7*DAY)
    x["vol_bin"]=pd.cut(x.vol288,[-np.inf,.15,.30,.60,np.inf],labels=False)
    x["up20"]=x.ret.ge(.20).astype(float)
    x["down20"]=x.ret.le(-.20).astype(float)
    x["up50"]=x.ret.ge(.50).astype(float)
    x["net20"]=x.up20-x.down20
    x["win_guard"]=x.netlong.ge(.20).astype(float)
    cols=["up20","down20","up50","net20","win_guard","netlong"]
    records=[]
    for k,st in MASK.items():
        f=x[x.stage.isin(st)].copy()
        f["take"]=f[k].gt(0).astype(float)
        eligible=f["take"]==1
        g=f.groupby(["week","stage","vol_bin"])
        average=g[cols+["take"]].transform("mean")
        y=(f[cols]-average[cols]).mul(f["take"]-average["take"],axis=0)
        # Common group averages make the numerator aggregate the actual minus expected hit count.
        weeks=y.groupby(f.week).sum().reindex(range(int(f.week.max())+1),fill_value=0.)
        coins=y.groupby(f.sym).sum()
        for n,col in enumerate(cols):
            raw=f.loc[eligible,col].mean()
            expectation=average.loc[eligible,col].mean()
            diff=raw-expectation
            assert abs(weeks[col].sum()/eligible.sum()-diff)<1e-9
            pw=inference.sign_p(weeks[col].values,SEED+106+n)
            ps=inference.sign_p(coins[col].values,SEED+126+n)
            records.append(dict(tag=tag,key=k,criterion=col,all_n=len(f),selected=int(eligible.sum()),
                              clusters=g.ngroups,selection=raw,expected=expectation,lift=diff,
                              p_week=pw,p_asset=ps,maximum=max(pw,ps)))
    return records


def main():
    assert (OUT/"final.csv").exists()
    table=pd.DataFrame([row for tag in ("test","external") for row in assess(tag)])
    table["holm"]=inference.holm(table.maximum)
    table.to_csv(D/"direction.csv",index=False)
    print(table[table.key=="E"].round(5).to_string(index=False))


if __name__=="__main__":
    main()
