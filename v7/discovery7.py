"""Aggregate screening only. Isolated 2021 and 2024-07..2025-06 development snapshots."""
from base7 import *
def stats():
    rows=[]
    for src,limit in (("history","2022-01-01"),("recent","2025-07-01")):
        end=tick(limit)-60*DAY
        x=pd.read_parquet(DATA/f"{src}_events.parquet")
        for h in HOURS:
            y=pd.read_parquet(DATA/f"{src}_dev{h}.parquet")
            z=y[y.t+h*12+3+DAY<=end]
            p=x.iloc[:len(z)].reset_index(drop=True)
            pd.testing.assert_frame_equal(z[SYMT],p[SYMT])
            assert not p.sym.eq(CASE).any()
            fs={"all":np.ones(len(z),bool),"large":p.run.ge(.35),"steady":p["last"].ge(-.0005),
                "large_steady":p.run.ge(.35)&p["last"].ge(-.0005),
                "neg":p["last"].le(-.001),"pos":p["last"].ge(.0005),
                "hot":p.run.ge(.5)&p["last"].ge(-.0005),
                "weak":p.cool12.le(-.7),"strong":p.now_flow12.ge(.08),"thin":p.now_flow12.le(-.08)}
            for k,phase in enumerate(KIND):
                for filt,flag in fs.items():
                    a=z[p[f"stage_{k}"].eq(1)&flag&z.L_net.notna()]
                    if len(a):
                        rows.append(dict(src=src,phase=phase,filter=filt,h=h,n=len(a),latest_signal=a.t.max(),
                              long=a.L_net.mean(),l_debit=a.L_debit.mean(),short=a.S_net.mean(),s_debit=a.S_debit.mean(),
                              s_price=a.S_price.mean(),risk=a.S_protected.mean(),win=a.S_hit.mean()))
    tab=pd.DataFrame(rows)
    tab.to_csv(DIAG/"discovery.csv",index=False)
    print(tab[tab["filter"].eq("all")].pivot(index=["src","phase"],columns="h",values=["n","long","short"]).round(4))
if __name__=="__main__": stats()
