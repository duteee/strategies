"""Verify the frozen methods, findings, experiment manifests, reports and local references."""
import re,base64
from html.parser import HTMLParser
from urllib.parse import unquote
import nbformat as nb
from base import *
from learn import NAMES
import experiment as exp

RELEASE=ROOT/"release.sha256"
D=OUT/"diagnostics"
R=D/"race"


class Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.images=0
        self.tables=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=="a" and "href" in a:
            self.links.append(a["href"])
        if tag=="img":
            assert a["src"].startswith("data:image/png;base64,")
            assert base64.b64decode(a["src"].split(",",1)[1]).startswith(b"\x89PNG")
            assert a.get("alt") and "No description" not in a["alt"]
            self.images+=1
        if tag=="table":
            self.tables+=1
        assert tag not in ("script","iframe")
        if tag=="link" and a.get("rel")=="stylesheet":
            assert not a["href"].startswith(("https:","http:","//"))


def documents():
    b=nb.read(ROOT/"Review_v4.ipynb",as_version=4)
    nb.validate(b)
    assert b.metadata.kernelspec.name=="quant"
    executed=0
    for cell in b.cells:
        if cell.cell_type=="code":
            executed+=1
            assert cell.execution_count==executed and all(o.output_type not in ("error","stream") for o in cell.outputs)
    scan=Scan()
    scan.feed((ROOT/"Research_v4.html").read_text(encoding="utf-8"))
    assert scan.tables==21 and scan.images==4
    links=[(ROOT,p) for p in scan.links]
    for path in (ROOT/"README.md",ROOT.parent/"README.md"):
        links.extend((path.parent,p) for p in re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf-8")))
    valid=0
    for base,p in links:
        if not p.startswith(("#","https:","http:")):
            assert (base/unquote(p.split("#")[0])).exists(),p
            valid+=1
    print("Verified",len(b.cells),"cells,",scan.tables,"tables,",scan.images,"embedded charts,",valid,"local link targets",flush=True)


def check_results():
    val=pd.read_csv(OUT/"validation.csv")
    d=pd.read_csv(OUT/"final.csv")
    assert list(d.key)==list(NAMES)==list(val.key)
    assert list(val.loc[val.pass_valid,"key"])==list(d.loc[d.valid,"key"])==list("CEG")
    assert json.loads((OUT/"accepted.json").read_text())==d.loc[d.passed,"key"].tolist()==[]
    for tag,field in [("test","main"),("external","external")]:
        a=pd.read_csv(OUT/f"{tag}.csv")
        assert list(a.key)==list(NAMES) and a.tag.eq(tag).all()
        np.testing.assert_allclose(a.ret,d[field])
        np.testing.assert_allclose(a.raw,a[list(inference.PRIMARY)].max(axis=1))
        np.testing.assert_allclose(a.holm,inference.holm(a.raw))
        assert a.holm.eq(1).all() and (a.lo_bp<=0).all()
        for z,failed in zip(a.itertuples(),d["failed_"+field]):
            assert " / ".join(exp.reasons(z))==failed
            p=OUT/tag
            orders=pd.read_parquet(p/f"{z.key}_trades.parquet")
            day=pd.read_csv(p/f"{z.key}_daily.csv")
            assert len(orders)==z.n and not orders.sym.eq(CASE).any()
            np.testing.assert_allclose([orders.pnl.sum()/ledger.CASH,day.net.sum(),day.stress.sum()],
                                       [z.ret,z.ret,z.stress],rtol=1e-8,atol=1e-10)
    x=pd.read_csv(R/"exploratory.csv")
    assert len(x)==12 and set(x.key)==set("MN") and not x.admitted.any()
    assert len(pd.read_csv(ROOT/"qlib_risk.csv"))==36
    sample=json.loads((ROOT/"qlib_sample.json").read_text())
    assert (sample["total"],sample["bars"],len(sample["direct"]))==(529,13603818,29)
    a=pd.read_csv(D/"coverage.csv").iloc[0]
    assert (a.n,a.new,a.prior,a.both,a.selected_E)==(983,540,389,330,129)
    missed=pd.read_csv(D/"attrition.csv")
    assert missed[missed.key=="E"].status.value_counts().to_dict()==dict(all_slots=7,late=27,on_time=61,same_open=26,same_reserved=8)
    assert len(pd.read_csv(D/"tail_discrimination.csv"))==8
    print("Primary 0/12 approved. 2 exploratory studies excluded. Orders and daily returns agree.",flush=True)


def artifacts():
    for lock in ("protocol","diagnostic_plan","race"):
        assert digest(ROOT/(lock+".md"))==(ROOT/(lock+".sha256")).read_text().strip().lower()
    verify(R/"locked.sha256")
    exp.check()
    for tag,n in [("recent",58),("history",96),("valid",61),("test",175),("external",64),("race",83)]:
        vals=json.loads((ROOT/("replica_"+tag+".json")).read_text())
        lock=exp.predicted_lock(tag) if tag in ("recent","history") else R/"locked.sha256" if tag=="race" else exp.FINAL
        assert digest(lock)==vals["lock"]
        parts=[p for p in vals.values() if isinstance(p,dict)]
        assert all(p["n"]==p["bytes"] for p in parts) and sum(p["n"] for p in parts)==n
    for file,n in [("alltests.log",17),("prices/tests.log",12),("check_stages.log",6),("check_book.log",6),("check_v2_synthetic.log",9)]:
        s=(ROOT/file).read_text(encoding="utf-8")
        assert f"Ran {n} tests" in s and "\nOK" in s,file
    assert "Exact rows 64192 instruments 581" in (ROOT/"forecast.log").read_text(encoding="utf-8")
    print("Verified experiment lock",digest(exp.FINAL),"and 537 file comparisons",flush=True)


def files():
    paths=[]
    for folder in [ROOT,ROOT/"qa",ROOT/"prices",ROOT/"history",ROOT/"minutes",ROOT/"dec",ROOT/"revision1"]:
        paths.extend(p for p in folder.iterdir() if p.is_file() and p!=RELEASE and
            p.suffix in {".py",".html",".ipynb",".md",".json",".sha256",".csv",".txt"})
    paths.extend(p for p in OUT.rglob("*") if p.is_file())
    return sorted(set(paths))


if __name__=="__main__":
    documents()
    check_results()
    artifacts()
    if sys.argv[1:]==["--seal"]:
        seal(RELEASE,files())
    if sys.argv[1:]!=["--preview"]:
        verify(RELEASE)
        print("Verified release entries",len(RELEASE.read_text().splitlines()),digest(RELEASE))
