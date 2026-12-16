"""Condition on future 50% episodes only for evaluating coverage. No training or account feedback."""
from base import *
import learn

D=OUT/"diagnostics"
R=D/"race"


def research():
    verify(R/"locked.sha256")
    a=pd.read_csv(D/"episodes.csv")
    a=a[a.sym.ne(CASE)].reset_index(drop=True)
    assert not (a.groupby('sym').t.diff()<DAY).any()
    f=learn.read_scores("test")
    g=pd.read_parquet(R/"frozen"/"scores.parquet")
    g=g[~g.case].reset_index(drop=True)
    assert np.array_equal(f[["sym","t"]].values,g[["sym","t"]].values)
    results=[]
    details=[]
    for k in [k for k in learn.NAMES if k not in ("D","H")]+["M","N"]:
        b=g if k in "MN" else f
        target=b.loc[b[k].gt(0)]
        times={s:z.t.to_numpy() for s,z in target.groupby("sym",sort=False,observed=True)}
        orders=pd.read_parquet((R if k in "MN" else OUT)/"test"/(k+"_trades.parquet"))
        assert orders.t.eq(orders.enter-2).all() and orders.sym.ne(CASE).all()
        slots={s:z.sort_values('t') for s,z in orders.groupby("sym",sort=False,observed=True)}
        lines=[]
        for row in a.itertuples():
            # Count new decisions only. Exclude positions carried from before the anchor.
            t=times.get(row.sym,np.array([],int))
            hit=t[(t>=row.t)&(t<=row.end)]
            if k in 'EG':
                assert bool(len(hit))==bool(getattr(row,"selected_"+k))
            opts=slots.get(row.sym)
            order=None
            if len(hit) and opts is not None:
                m=opts.loc[opts.t.between(row.t,row.end)]
                if len(m):
                    order=m.iloc[0]
                    assert order.t in hit and len(m)==1
            # VWAP of the complete 5-min entry bar must be available before the cutoff close.
            lead=5*(row.end-order.enter) if order is not None else np.nan
            lines.append(dict(key=k,sym=row.sym,t=row.t,end=row.end,liquid=row.liquid,selected=len(hit)>0,
                         fill=order is not None,lead=lead,strict=lead>0,half_hour=lead>=30))
        z=pd.DataFrame(lines)
        details.append(z)
        for sample,rows in [("all",z),("liquid",z[z.liquid])]:
            results.append(dict(key=k,sample=sample,n=len(rows),selected=rows.selected.sum(),
               fill=rows['fill'].sum(),strict=rows.strict.sum(),half_hour=rows.half_hour.sum(),
               coverage=rows.strict.mean(),median_min=rows.loc[rows.strict,'lead'].median()))
    out=pd.DataFrame(results)
    assert out['fill'].le(out.selected).all() and out.strict.le(out['fill']).all()
    assert out.half_hour.le(out.strict).all()
    pd.concat(details).to_csv(D/"entry_times.csv",index=False)
    out.to_csv(D/"entry_coverage.csv",index=False)
    print(out.query("sample=='all'").to_string(index=False))


if __name__=="__main__":
    research()
