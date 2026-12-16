"""Read-only verification of the primary and supplemental branches and report references."""
import re,base64
from html.parser import HTMLParser
from urllib.parse import unquote
import nbformat as nb
from context import *
import study,micro

RELEASE=HOME/"release.sha256"
D=OUT/"diagnostics"
M=OUT/"micro"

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
    b=nb.read(HOME/"Review_v5.ipynb",as_version=4)
    nb.validate(b)
    assert b.metadata.kernelspec.name=="quant"
    executed=0
    for cell in b.cells:
        if cell.cell_type=="code":
            executed+=1
            assert cell.execution_count==executed and all(o.output_type not in ("error","stream") for o in cell.outputs)
    scan=Scan()
    scan.feed((HOME/"Research_v5.html").read_text(encoding="utf-8"))
    assert scan.tables>=24 and scan.images==5
    links=[(HOME,p) for p in scan.links]
    for path in (HOME/"README.md",HOME.parent/"README.md"):
        links.extend((path.parent,p) for p in re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf-8")))
    valid=0
    for base,p in links:
        if not p.startswith(("#","https:","http:")):
            assert (base/unquote(p.split("#")[0])).exists(),p
            valid+=1
    print("Verified",len(b.cells),"cells,",scan.tables,"tables,",scan.images,"embedded charts,",valid,"local link targets",flush=True)



def research():
    for p in ("protocol","micro_plan"):
        assert digest(HOME/(p+".md"))==(HOME/(p+".sha256")).read_text().lower().strip()
    study.exp.check()
    for p in (study.METHOD,study.PREDICT,study.DEVELOP,study.FINAL,micro.MICRO):
        check(p)
    check(HOME/"depth/audit.sha256")
    for line in (HOME/"minute/files.sha256").read_text(encoding="utf-8").splitlines():
        h,name=line.split(None,1)
        assert digest(HOME/"minute"/name)==h,name
    hashes=json.loads((HOME/"position/verification.json").read_text(encoding="utf-8"))["sha256"]
    for name,h in hashes.items():
        assert digest(HOME/"position"/name)==h,name
    snap=pd.read_csv(HOME/"snapshot_check.csv")
    assert len(snap)==529 and snap.bars.sum()==13603818
    assert len(pd.read_csv(HOME/"qlib_risk.csv"))==36
    d=pd.read_csv(OUT/"final.csv")
    assert list(d.key)==list(study.LABELS) and list(d.loc[d.valid,"key"])==["Direct"]
    assert not d.historical_pass.any()
    assert json.loads((OUT/"historical.json").read_text())==json.loads((OUT/"accepted.json").read_text())==[]
    for tag in ("external","valid","test"):
        tab=pd.read_csv(OUT/f"{tag}.csv")
        assert list(tab.key)==list(study.LABELS)
        for z in tab.itertuples():
            a=pd.read_parquet(OUT/tag/(z.key+"_trades.parquet"))
            day=pd.read_csv(OUT/tag/(z.key+"_daily.csv"))
            assert len(a)==z.n and not a.sym.eq(CASE).any()
            np.testing.assert_allclose([a.pnl.sum()/100000,day.net.sum(),day.stress.sum()],[z.ret,z.ret,z.stress],atol=1.e-11)
            if tag!="valid":
                assert np.isclose(z.raw,max(getattr(z,k) for k in b.inference.PRIMARY))
                assert z.holm==1 and z.lo_bp<=0
                assert d.set_index("key").loc[z.key,"failed_"+tag]==" / ".join(study.exp.reasons(z))
        if tag!="valid":
            np.testing.assert_allclose(tab.holm,b.inference.holm(tab.raw))
    assert pd.read_csv(D/"coverage.csv").v5.to_list()==[542,343]
    assert pd.read_csv(D/"edge_windows.csv").known_gap109.sum()==0
    x=pd.read_csv(M/"coverage.csv")
    assert x.events.sum()==30321 and x.minute.sum()==30313 and x.oi.sum()==25753
    assert x[x["case"]].events.sum()==80
    variants=pd.read_csv(M/"accounts.csv")
    assert not variants.eligible.any() and set(variants.key)==set(micro.NAMES)
    for z in variants.itertuples():
        p=pd.read_parquet(M/z.tag/(z.key+"_trades.parquet"))
        assert z.n==len(p) and not p.sym.eq(CASE).any()
        start=pd.Timestamp(z.since)
        day=pd.read_csv(M/z.tag/(z.key+"_daily.csv"))
        assert pd.Timestamp(day.date.iloc[0])==start
        np.testing.assert_allclose(day.net.sum(),z.ret,atol=1.e-11)
    for path,size in (("increment",8),("mechanisms",15)):
        q=pd.read_csv(M/(path+".csv"))
        if path=="mechanisms":
            q=q[q.tag=="test"]
        assert len(q)==size
        np.testing.assert_allclose(q.holm,b.inference.holm(q.raw))
    ix=pd.read_csv(HOME/"prefix_check.csv")
    assert len(ix)==8 and ix.events.sum()==189355 and ix.decisions.sum()==2272260 and ix.different.sum()==0
    assert ix.tree_max.max()<1.e-10 and ix.cnn_max.max()<1.e-5
    reg=pd.read_csv(D/"realization.csv")
    assert len(reg)==72
    ref=pd.concat([pd.read_csv(OUT/f"{tag}.csv")[["tag","key","ret","n"]] for tag in ("external","test","valid")])
    r=reg.merge(ref,on=["tag","key"],validate="many_to_one")
    assert len(r)==len(reg) and (r.n==r.orders).all()
    assert (r.realized_given_terminal<=r.filled).all() and (r.filled<=r.terminal).all()
    np.testing.assert_allclose(r.net_given_terminal+r.rest,r.ret,atol=1.e-11)
    print("Checked upstream, V5 data, all historical gates, ledger and micro comparisons.",flush=True)


def replica():
    for k,n in [("train",134),("account",303),("micro",183)]:
        r=json.loads((HOME/("replication_"+k+".json")).read_text())
        assert r["method"]==digest(study.METHOD) and r["predictions"]==digest(study.PREDICT)
        assert r["total"]>0 and r["total"]==r["byte_identical"]+len(r["exact_numeric_only"])
        assert r["total"]==n==r["byte_identical"]
        print("Reproduced",k,r["total"],"byte-identical",r["byte_identical"])
    for name,n in [("tests.log",15),("position/tests.log",12),("minute/tests.log",12),("depth_tests.log",12)]:
        s=(HOME/name).read_text(encoding="utf-8")
        assert f"Ran {n} tests" in s and "\nOK" in s


def files():
    paths=[]
    for folder in [HOME,HOME/"minute",HOME/"depth",HOME/"position",HOME/"initial_run"]:
        paths.extend(p for p in folder.iterdir() if p.is_file() and p!=RELEASE and
            p.suffix in {".py",".html",".ipynb",".md",".json",".sha256",".csv",".txt",".parquet",".npy"})
    paths.extend(p for p in OUT.rglob("*") if p.is_file())
    return sorted(set(paths))

if __name__=="__main__":
    documents()
    replica()
    research()
    if sys.argv[1:]==["--seal"]:
        lock(RELEASE,files())
    if sys.argv[1:]!=["--preview"]:
        check(RELEASE)
        print("Verified release entries",len(RELEASE.read_text().splitlines()),digest(RELEASE))
