"""Check local links, notebook execution, historical gates, and content hashes without rewriting results."""
import sys,re,base64
from html.parser import HTMLParser
from urllib.parse import unquote
import nbformat as nb
from common import *
from run_experiment import DESIGN,DEVELOP,EVALUATION
from panels import NAMES

RELEASE=ROOT/"release.sha256"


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
            self.images+=1
        if tag=="table":
            self.tables+=1
        assert tag not in ("script","iframe")
        if tag=="link" and a.get("rel")=="stylesheet":
            assert not a["href"].startswith(("https:","http:","//"))


def audit():
    for lock in (DESIGN,DEVELOP,EVALUATION,OUT/"diagnostics/continuation/predictions.sha256"):
        verify(lock)
    for name in ("protocol","pairs","continuation","stability"):
        assert digest(ROOT/(name+".md"))==(ROOT/(name+".sha256")).read_text().strip().lower()
    rep=json.loads((ROOT/"replication.json").read_text())
    assert rep["evaluation_hash"]==digest(EVALUATION)
    assert [rep[k]["bytes"] for k in ("weights","development_predictions","evaluation")]==[99,4,232]
    q=pd.read_csv(ROOT/"snapshot_check.csv")
    assert len(q)==529 and q.bars.sum()==13603818
    assert len(pd.read_csv(ROOT/"qlib_risk.csv"))==13
    for p,n in [("tests.log",17),("depth/unit_v3.log",9),("cross/unit_v3.log",8),("interest/unit_v3.log",7)]:
        s=(ROOT/p).read_text(encoding="utf-8")
        assert f"Ran {n} tests" in s and "\nOK" in s
    b=nb.read(ROOT/"Review_v3.ipynb",as_version=4)
    nb.validate(b)
    assert b.metadata.kernelspec.name=="quant"
    for cell in b.cells:
        if cell.cell_type=="code":
            assert cell.execution_count and all(o.output_type not in ("error","stream") for o in cell.outputs)
    scan=Scan()
    scan.feed((ROOT/"Research_v3.html").read_text(encoding="utf-8"))
    assert scan.tables==17 and scan.images==4
    links=[(ROOT,p) for p in scan.links]
    for path in (ROOT/"README.md",ROOT.parent/"README.md"):
        links.extend((path.parent,p) for p in re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf-8")))
    valid=0
    for base,p in links:
        if not p.startswith(("#","https:","http:")):
            assert (base/unquote(p.split("#")[0])).exists(),p
            valid+=1
    d=pd.read_csv(OUT/"final.csv")
    assert list(d.key)==list(NAMES) and d.pass_valid.sum()==4
    assert json.loads((OUT/"accepted.json").read_text())==d.loc[d.passed,"key"].tolist()==[]
    for study,n in [("pairs",9),("continuation",3)]:
        f=pd.read_csv(OUT/"diagnostics"/study/"exploratory.csv")
        assert f.key.nunique()==n and not f.eligible.any()
    print("Verified",len(b.cells),"cells,",scan.tables,"tables,",scan.images,"embedded charts,",valid,"local links")
    print("Primary eligibility 0 of 13. Verified first-stage and evaluation locks.")


def files():
    items=[p for p in ROOT.iterdir() if p.is_file() and p!=RELEASE and
           p.suffix in {".py",".html",".ipynb",".md",".json",".sha256",".csv",".txt"}]
    for name in ("depth","interest","cross","minutes","flow_dec"):
        items.extend(p for p in (ROOT/name).iterdir() if p.is_file() and
                     p.suffix in {".py",".csv",".parquet",".sha256",".json",".md"})
    items.extend(p for p in OUT.rglob("*") if p.is_file())
    return sorted(set(items))


if __name__=="__main__":
    audit()
    if sys.argv[1:]==["--seal"]:
        seal(RELEASE,files())
    verify(RELEASE)
    print("Verified",len(RELEASE.read_text().splitlines()),"release entries",digest(RELEASE))
