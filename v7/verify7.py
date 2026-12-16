"""Verify frozen inputs, leg accounting, the decision table and rendered local evidence."""
from rules7 import *
from run7 import links
import ledger7,subprocess
HERE=ROOT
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
    f=nb.read(HERE/"Review_v7.ipynb",as_version=4)
    nb.validate(f)
    assert f.metadata.kernelspec.name=="quant"
    n=0
    for cell in f.cells:
        if cell.cell_type=="code":
            n+=1
            assert cell.execution_count==n and all(o.output_type not in ("error","stream") for o in cell.outputs)
    s=Scan()
    s.feed((HERE/"Research_v7.html").read_text(encoding="utf8"))
    assert s.tables==19 and s.charts==4
    links=[(HERE,p) for p in s.links]
    for p in (HERE/"README.md",HERE/"protocol.md",HERE/"amendments.md",HERE.parent/"README.md"):
        links.extend((p.parent,q) for q in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf8")))
    k=0
    for folder,q in links:
        if not q.startswith(("#","https:","http:")):
            assert (folder/unquote(q.split("#")[0])).exists(),q
            k+=1
    print("Notebook",len(f.cells),"cells,",s.tables,"tables,",s.charts,"figures,",k,"valid local links")

def check_ledger(tag,row):
    d=OUT/tag
    key=row.key
    orders=pd.read_parquet(d/f"{key}_orders.parquet")
    assert not orders.sym.eq(CASE).any()
    assert len(orders)==row.planned and orders.missed.sum()==row.missed
    assert orders.groupby("sym").t.diff().dropna().ge(horizon(key)+3).all()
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
        when,_=ledger7.entries(key,orders,shock)
        expected_t=orders.assign(expected=when).set_index(["sym","t","side"]).expected
        assert expected_t.index.is_unique
        np.testing.assert_array_equal(f.enter,expected_t.loc[pd.MultiIndex.from_frame(f[["sym","t","side"]])])
        np.testing.assert_allclose(f.pnl,f.price+f.funding-f.fees-f.penalty,atol=1e-7)
        np.testing.assert_allclose([curve[amount].sum(),f.pnl.sum()],CASH*expected,atol=1.e-6)
        np.testing.assert_allclose(curve[amount].to_numpy().reshape(-1,DAY).sum(1)/CASH,day["stress" if shock else "net"],atol=1.e-12)
        assert int(f.share.gt(1.).sum())==(row.stress_over if shock else row.over_volume)

def validate():
    assert digest(ROOT/"protocol.md")== (ROOT/"protocol.sha256").read_text().strip()
    for h in links()+[SETUP,VALID,TESTED,ROOT/"clock/audit.sha256"]:
        verify(h)
    for args in [["audit/verify.py"],["clock/verify_clock.py"],["premium/verify.py","--only-seal"]]:
        subprocess.run([sys.executable,"-B",*args],cwd=ROOT,check=True)
    dec=pd.read_csv(OUT/"final.csv").set_index("key")
    assert len(dec)==18 and list(dec.index)==list(LABELS)
    assert not dec.valid.any() and not dec.historical_pass.any()
    assert json.loads((OUT/"accepted.json").read_text())==json.loads((OUT/"historical.json").read_text())==[]
    assert len(pd.read_csv(DIAG/"qlib.csv"))==54
    legs=pd.read_csv(DIAG/"legs.csv")
    assert len(legs)==57
    for tag in TAGS:
        x=pd.read_csv(OUT/f"{tag}.csv")
        assert list(x.key)==list(LABELS)
        total=legs[legs.tag.eq(tag)].groupby("key").pnl.sum()
        np.testing.assert_allclose(total.loc[x.key],x.ret,atol=1.e-11)
        assert not x.pass_valid.any()
        for r in x.itertuples():
            check_ledger(tag,r)
            if tag=="valid":
                assert r.pass_valid==(min(r.ret,r.stress,r.q3,r.q4)>0 and r.n>=40 and r.coins>=15)
            else:
                assert np.isclose(r.raw,max(getattr(r,k) for k in b.inference.PRIMARY))
                assert dec.loc[r.key,"failed_"+tag]==" / ".join(experiment.reasons(r))
        if tag!="valid":
            np.testing.assert_allclose(x.holm,b.inference.holm(x.raw))
            np.testing.assert_allclose(dec[tag],x.ret)
            np.testing.assert_allclose(dec[tag+"_p"],x.holm)
            paired=pd.read_csv(OUT/f"{tag}_pairs.csv")
            assert list(zip(paired.model,paired.baseline))==PAIR
            np.testing.assert_allclose(paired.holm,b.inference.holm(paired.p))
            vals=x.set_index("key").ret
            np.testing.assert_allclose(paired.delta,[vals[a]-vals[c] for a,c in PAIR],atol=1e-12)
        print(tag,len(x),"strategies verified",flush=True)
    for task in ("history","recent","account"):
        obj=json.loads((ROOT/f"replica_{task}.json").read_text())
        count=len(files(OUT)) if task=="account" else sum(len(files(FIT/k)) for k,s in FOLDS.items() if s[0]==task)
        assert obj["same"]==obj["count"]==count and not obj["different"]
        assert obj["method"]==digest(SETUP)
        print(task,count,"byte-identical in independent rerun")
    sup=pd.read_csv(DIAG/"minute_supplement.csv")
    assert sup.remaining.sum()==2 and sup.earlier_missing.sum()==110 and sup.total.sum()==9890
    assert json.loads((DIAG/"reload.json").read_text())["signals"]==3082932
    print("Verified account reservations, cash flows, adverse prices and decisions.")

if __name__=="__main__":
    assert sys.argv[1:] in ([],["--check"],["--seal"])
    pages()
    validate()
    if sys.argv[1:]==["--seal"]:
        items=[p for p in ROOT.iterdir() if p.is_file() and p!=RELEASE and p.suffix!=".log"]
        for d in (OUT,DATA,FIT,DIAG,ROOT/"audit",ROOT/"initial_training",ROOT/"monthly_only"):
            items.extend(p for p in files(d) if p.suffix not in {".log",".pyc"})
        items.extend([ROOT/"clock/audit.sha256",ROOT/"premium/audit.sha256",V4/"minutes.py"])
        seal(RELEASE,items)
    if sys.argv[1:]!=["--check"] or RELEASE.exists():
        verify(RELEASE)
        print("Verified release",digest(RELEASE))
