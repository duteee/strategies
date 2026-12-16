"""Offline verification. Rebuild labels, refit, reselect and replay in an isolated temporary directory."""
from pathlib import Path
import tempfile
import pandas as pd
import numpy as np
import json

import data, choose, model, evaluate, explain
from data import ROOT, DATA, OUT, sha


def compare(files, dest):
    checked=0
    identical=0
    for f in files:
        g=dest/f.relative_to(OUT)
        assert g.is_file(), g
        if sha(f)==sha(g):
            identical+=1
        elif f.suffix==".parquet":
            pd.testing.assert_frame_equal(pd.read_parquet(f),pd.read_parquet(g),check_exact=True)
        elif f.suffix==".csv":
            pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(g),check_exact=True)
        else:
            raise ValueError("Different bytes for "+f.name)
        checked+=1
    print("Matched",checked,"files including",identical,"byte-identical",flush=True)
    return checked,identical


def verify():
    choose.verify("design.sha256")
    choose.verify(evaluate.LOCK)
    count=0
    for tag in data.PANELS:
        for r in pd.read_csv(DATA/tag/"quality.csv").itertuples():
            f=DATA/tag/(r.sym+".npy")
            assert sha(f)==r.sha256, f
            count+=1
    print("Verified",count,"instrument panels",flush=True)
    return count


def main():
    count=verify()
    report={"panel_hashes":count}
    with tempfile.TemporaryDirectory(prefix="replica_",dir=ROOT) as tmp:
        dest=Path(tmp).resolve()
        if dest.parent!=ROOT.resolve() or not dest.name.startswith("replica_"):
            raise RuntimeError("Unexpected temporary directory")
        # Preserve all original research files. Price loads continue to use the verified arrays.
        model.MODEL=choose.MODEL=dest/"model"
        choose.OUT=dest
        model.DATA=dest/"labels"
        for tag in ["init","train","valid"]:
            (model.DATA/tag).mkdir(parents=True,exist_ok=True)
        model.fit()
        for tag in ["init","train","valid"]:
            pd.testing.assert_frame_equal(pd.read_parquet(model.DATA/tag/"labelled.parquet"),
                                          pd.read_parquet(DATA/tag/"labelled.parquet"),check_exact=True)
        report["training"]=compare(list((OUT/"model").glob("*")),dest)
        choose.main()
        report["selection"]=compare([OUT/"selected.csv",OUT/"validation.csv"],dest)
        evaluate.OUT=dest
        evaluate.TRIALS=explain.TRIALS=dest/"replays"
        evaluate.run()
        explain.OUT=dest
        explain.review()
        files=[p for p in OUT.rglob("*") if p.is_file() and p.parent!=OUT/"model"
               and p.suffix in {".csv",".json",".parquet"}]
        report["evaluation"]=compare(files,dest)
    report["evaluation_lock"]=sha(ROOT/evaluate.LOCK)
    (ROOT/"replication.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    main()
