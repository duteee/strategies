"""Verify frozen inputs, leg accounting, the decision table and rendered local evidence."""
from run8 import *
HERE=HOME
import re,nbformat as nb
from urllib.parse import unquote
from html.parser import HTMLParser

RELEASE=HERE/"release.sha256"
class Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables=0
        self.links=[]
        self.charts=0
    def handle_starttag(self,tag,attrs):
        data=dict(attrs)
        assert tag not in ("script","iframe")
        if tag=="a" and "href" in data:
            self.links.append(data["href"])
        if tag=="table":
            self.tables+=1
        if tag=="img":
            assert data["src"].startswith("data:image/png;base64,iVBOR")
            assert data["alt"] and "No description" not in data["alt"]
            self.charts+=1

def pages():
    f=nb.read(HERE/"Review_v8.ipynb",as_version=4)
    nb.validate(f)
    assert f.metadata.kernelspec.name=="quant"
    n=0
    for cell in f.cells:
        if cell.cell_type=="code":
            n+=1
            assert cell.execution_count==n and all(o.output_type not in ("error","stream") for o in cell.outputs)
    s=Scan()
    s.feed((HERE/"Research_v8.html").read_text(encoding="utf8"))
    assert s.tables==13 and s.charts==3
    links=[(HERE,p) for p in s.links]
    for p in (HERE/"README.md",HERE/"protocol.md",HERE.parent/"README.md"):
        links.extend((p.parent,q) for q in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf8")))
    k=0
    for folder,q in links:
        if not q.startswith(("#","https:","http:")):
            assert (folder/unquote(q.split("#")[0])).exists(),q
            k+=1
    print("Notebook",len(f.cells),"cells,",s.tables,"tables,",s.charts,"figures,",k,"valid local links")

def check_ledger(tag,row):
    d=RESULT/tag
    key=row.key
    orders=pd.read_parquet(d/f"{key}_orders.parquet")
    assert not orders.sym.eq(CASE).any()
    assert len(orders)==row.planned and orders.missed.sum()==row.missed
    assert orders.groupby("sym").t.diff().dropna().ge(hours8(key)+3).all()
    curve=pd.read_parquet(d/f"{key}_5m.parquet",columns=["open_orders","pnl","stress"])
    assert curve.open_orders.between(0,10).all() and len(curve)==WINS[tag][1]-WINS[tag][0]
    day=pd.read_csv(d/f"{key}_daily.csv")
    for shock in (False,True):
        label="stress" if shock else "trades"
        amount="stress" if shock else "pnl"
        expected=row.stress if shock else row.ret
        f=pd.read_parquet(d/f"{key}_{label}.parquet")
        assert len(orders)-len(f)==(row.stress_missed if shock else row.missed)
        if not shock:
            assert row.n==row.longs+row.shorts==len(f) and f.side.eq(-1).sum()==row.shorts
        assert f.side.isin((-1,1)).all() and f.enter.lt(f.leave).all()
        assert not f.sym.eq(CASE).any()
        when,_=conditional_entries(key,orders,shock)
        expected_t=orders.assign(expected=when).set_index(["sym","t","side"]).expected
        assert expected_t.index.is_unique
        np.testing.assert_array_equal(f.enter,expected_t.loc[pd.MultiIndex.from_frame(f[["sym","t","side"]])])
        np.testing.assert_allclose(f.pnl,f.price+f.funding-f.fees-f.penalty,atol=1e-7)
        np.testing.assert_allclose([curve[amount].sum(),f.pnl.sum()],CASH*expected,atol=1.e-6)
        np.testing.assert_allclose(curve[amount].to_numpy().reshape(-1,DAY).sum(1)/CASH,day["stress" if shock else "net"],atol=1.e-12)
        assert int(f.share.gt(1.).sum())==(row.stress_over if shock else row.over_volume)

def validate():
    require(SPEC,PRED,LOCK,DONE)
    verify(V7/"release.sha256")
    final=pd.read_csv(RESULT/"final.csv").set_index("key")
    assert list(final.index)==KEYS and not final.historical_pass.any()
    assert final.valid.sum()==4 and final.query("not control").valid.sum()==2
    assert json.loads((RESULT/"accepted.json").read_text())==json.loads((RESULT/"historical.json").read_text())==[]
    di=HOME/"diagnostics"
    assert len(pd.read_csv(di/"qlib.csv"))==30
    early=pd.read_csv(di/"early.csv")
    for tag in TAGS:
        df=pd.read_csv(RESULT/(tag+".csv"))
        assert list(df.key)==KEYS
        matched(tag,RESULT)
        np.testing.assert_array_equal(df.pass_valid,final.valid)
        for r in df.itertuples():
            check_ledger(tag,r)
        if tag=="valid":
            np.testing.assert_array_equal((df.q3>0)&(df.q4>0)&(df.ret>0)&(df.stress>0)&(df.n>=40)&(df.coins>=15),df.pass_valid)
        else:
            pairs=pd.read_csv(RESULT/f"{tag}_pairs.csv")
            assert list(zip(pairs.model,pairs.baseline))==COMPARE
            np.testing.assert_allclose(pairs.holm,b.inference.holm(pairs.p))
            raw=df[list(b.inference.PRIMARY)].max(axis=1)
            np.testing.assert_allclose(df.raw,raw)
            np.testing.assert_allclose(df.holm,b.inference.holm(raw))
            vals=np.concatenate([*[pd.read_csv(z/"output"/(tag+".csv")).raw for z in (PRIOR,V6,V7)],raw])
            assert len(vals)==50
            np.testing.assert_allclose(df.pool50,b.inference.holm(vals)[-10:])
            np.testing.assert_allclose(final[tag],df.ret)
            np.testing.assert_allclose(final[tag+"_p"],df.pool50)
            for r in df.itertuples():
                bad=experiment.reasons(r)
                if r.pool50>.05: bad.append("Holm50")
                g=pairs[pairs.model==r.key]
                if len(g) and not ((g.delta>0)&(g.holm<=.05)).all(): bad.append("择时增量")
                assert final.loc[r.key,"failed_"+tag]==" / ".join(bad)
            orig=pd.read_csv(OUT/(tag+".csv")).set_index("key")
            ret=df.set_index("key").ret
            for z in pairs.itertuples():
                base=ret[z.baseline] if z.baseline in ret else orig.loc[z.baseline,"ret"]
                np.testing.assert_allclose(z.delta,ret[z.model]-base,atol=1.e-10)
                if z.model.startswith("Exit"):
                    row=early[early.tag.eq(tag)&early.key.eq(z.model)].iloc[0]
                    np.testing.assert_allclose([row.net,row.price15+row.fee15+row.after_price+row.after_fee+row.costs],
                                               z.delta,atol=1e-10)
        print(tag,len(df),"account, timing and statistical checks passed")
    v=pd.read_csv(di/"minute_supplement.csv")
    assert v.total.sum()==5223 and v.earlier_missing.sum()==43 and v.remaining.sum()==0
    for task,d in [("models",MODEL),("accounts",RESULT)]:
        z=json.loads((HOME/(task+".json")).read_text())
        assert z["identical"]==z["count"]==len(files(d)) and not z["different"]
        assert z["method"]==digest(SPEC) and z["predictions"]==digest(PRED)
        print(task,z["count"],"byte-identical in independent repeat")
    print("Verified V7 snapshot, held-out symbol exclusion, fills, cash and decisions.")

if __name__=="__main__":
    assert sys.argv[1:] in ([],["--check"],["--seal"])
    pages()
    validate()
    if sys.argv[1:]==["--seal"]:
        items=[f for f in HOME.iterdir() if f.is_file() and f!=RELEASE and f.suffix!=".log"]
        pack(RELEASE,[*items,*files(RESULT),*files(MODEL),*files(HOME/"diagnostics")])
    if sys.argv[1:]!=["--check"] or RELEASE.exists():
        require(RELEASE)
        print("Verified release",digest(RELEASE))
