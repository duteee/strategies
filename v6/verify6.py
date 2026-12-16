"""Verify frozen inputs, leg accounting, the decision table and rendered local evidence."""
from shared6 import *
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
    f=nb.read(HERE/"Review_v6.ipynb",as_version=4)
    nb.validate(f)
    assert f.metadata.kernelspec.name=="quant"
    n=0
    for cell in f.cells:
        if cell.cell_type=="code":
            n+=1
            assert cell.execution_count==n and all(o.output_type not in ("error","stream") for o in cell.outputs)
    s=Scan()
    s.feed((HERE/"Research_v6.html").read_text(encoding="utf8"))
    assert s.tables==14 and s.charts==3
    links=[(HERE,p) for p in s.links]
    for p in (HERE/"README.md",HERE/"protocol.md",HERE.parent/"README.md"):
        links.extend((p.parent,q) for q in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf8")))
    k=0
    for folder,q in links:
        if not q.startswith(("#","https:","http:")):
            assert (folder/unquote(q.split("#")[0])).exists(),q
            k+=1
    print("Notebook",len(f.cells),"cells,",s.tables,"tables,",s.charts,"figures,",k,"valid local links")

def validate():
    assert digest(HERE/"protocol.md")== (HERE/"protocol.sha256").read_text().strip()
    for p in (METHOD,PREDICT,VALID,AUDIT):
        verify(p)
    ctx.check(study.METHOD)
    ctx.check(study.PREDICT)
    ctx.check(study.FINAL)
    ctx.check(PRIOR/"release.sha256")
    experiment.check()
    legs=pd.read_csv(HERE/"diagnostics/legs.csv")
    assert len(legs)==39
    assert len(pd.read_csv(HERE/"diagnostics/qlib.csv"))==30
    dec=pd.read_csv(STORE/"final.csv").set_index("key")
    assert list(dec.index)==list(LABELS) and not dec.valid.any() and not dec.historical_pass.any()
    assert json.loads((STORE/"accepted.json").read_text())==json.loads((STORE/"historical.json").read_text())==[]
    for tag in TAGS:
        x=pd.read_csv(STORE/(tag+".csv"))
        assert len(x)==10 and list(x.key)==list(LABELS)
        a=legs[legs.tag.eq(tag)].groupby("key").net.sum()
        np.testing.assert_allclose(a.loc[x.key],x.ret,atol=1.e-11)
        for r in x.itertuples():
            f=pd.read_parquet(STORE/tag/f"{r.key}_trades.parquet")
            assert r.n==r.longs+r.shorts==len(f) and int(f.side.eq(-1).sum())==r.shorts
            assert not f.sym.eq(CASE).any() and (f.enter==f.t+2).all()
            assert f.groupby("sym").t.diff().dropna().ge(DAY+3).all()
            c=pd.read_parquet(STORE/tag/f"{r.key}_5m.parquet")
            assert c.open_orders.max()<=10 and len(c)==WINS[tag][1]-WINS[tag][0]
            np.testing.assert_allclose([c.pnl.sum(),c.stress.sum(),f.pnl.sum()],CASH*np.array([r.ret,r.stress,r.ret]),atol=1.e-6)
            if tag!="valid":
                assert np.isclose(r.raw,max(getattr(r,k) for k in b.inference.PRIMARY))
                assert dec.loc[r.key,"failed_"+tag]==" / ".join(experiment.reasons(r))
        if tag!="valid":
            np.testing.assert_allclose(x.holm,b.inference.holm(x.raw))
            paired=pd.read_csv(STORE/f"{tag}_pairs.csv")
            np.testing.assert_allclose(paired.holm,b.inference.holm(paired.p))
    for task,path in [("fit",MODEL),("account",STORE)]:
        obj=json.loads((HERE/f"replica_{task}.json").read_text())
        assert obj["identical"]==obj["files"]==len(files(path)) and not obj["different"]
        assert obj["predictions"]==digest(PREDICT) and obj["method"]==digest(METHOD)
        print(task,len(files(path)),"byte-identical")
    print("Verified prior snapshots, thresholds, PnL, account directions and decisions.")

if __name__=="__main__":
    pages()
    validate()
    if sys.argv[1:]==["--seal"]:
        items=[p for p in HERE.iterdir() if p.is_file() and p!=RELEASE and p.suffix not in (".log",)]
        lock(RELEASE,[*items,*files(STORE),*files(HERE/"diagnostics")])
    verify(RELEASE)
    print("Verified release",digest(RELEASE))
