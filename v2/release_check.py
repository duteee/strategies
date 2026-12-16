"""Fail if the published conclusions or references diverge from the frozen results."""
import json
import re
from html.parser import HTMLParser
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd
from data import ROOT,OUT,sha
from choose import verify
from evaluate import LOCK


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.plots=0
        self.tables=0

    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        assert tag!="script"
        if tag=="a" and "href" in attrs:
            self.links.append(attrs["href"])
        if tag=="img":
            assert attrs["src"].startswith("data:image/png;base64,") and attrs.get("alt")
            self.plots+=1
        if tag=="table":
            self.tables+=1


def main():
    verify("design.sha256")
    verify(LOCK)
    replica=json.loads((ROOT/"replication.json").read_text())
    assert replica["evaluation_lock"]==sha(ROOT/LOCK)
    assert all(replica[key][0]==replica[key][1] for key in ("training","selection","evaluation"))
    accepted=json.loads((OUT/"accepted.json").read_text())
    ag=pd.read_csv(OUT/"final.csv")
    assert ag.loc[ag.passed,"key"].tolist()==accepted==[]
    assert len(ag)==8 and ag.pass_valid.sum()==2
    assert len(pd.read_csv(OUT/"validation.csv"))==100
    stress=pd.read_csv(OUT/"minute_supplement.csv")
    assert stress.remaining.sum()==0
    np.testing.assert_allclose(ag.sharpe_daily,pd.read_csv(ROOT/"qlib_risk.csv").information_ratio)
    html=(ROOT/"Research_v2.html").read_text(encoding="utf-8")
    check=Links()
    check.feed(html)
    links=[(ROOT,p) for p in check.links]
    assert check.plots==3 and check.tables==11
    for f in (ROOT.parent/"README.md",ROOT.parent/"legacy/README.md",ROOT/"legacy_audit.md"):
        links.extend((f.parent,k) for k in re.findall(r"\]\(([^)]+)\)",f.read_text(encoding="utf-8")))
    count=0
    for base,link in links:
        if not link.startswith(("#","https:","http:")):
            assert (base/link.split("#")[0]).exists(),link
            count+=1
    nb=nbformat.read(ROOT/"Review_v2.ipynb",as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type=="code":
            assert cell.execution_count and not any(o.output_type=="error" for o in cell.outputs)
    for row in (ROOT.parent/"legacy/removed.sha256").read_text().splitlines():
        name=row.split(" ",1)[1].replace(chr(92),"/")
        assert not (ROOT.parent/name).exists() and not (ROOT.parent/"legacy"/name).exists()
    assert not list((ROOT.parent/"legacy").glob("*.py"))
    print(f"Release verified: {len(nb.cells)} cells, {check.plots} plots, {check.tables} tables, {count} local links, no accepted strategy.")


if __name__=="__main__":
    main()
