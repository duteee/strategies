"""Offline archive-integrity audit. Recompute which files were actually used in every panel."""
import pandas as pd
from data import DATA, PANELS, ROOT, CACHE, path, sha
from reproduce import verify


def check():
    verify()
    seen={}
    for tag in PANELS:
        for r in pd.read_csv(DATA/tag/"inputs.csv").itertuples():
            if r.source=="daily":
                p=ROOT/"december/bars"/(r.sym+".csv")
            elif r.source=="api":
                p=ROOT/"december/funding"/(r.sym+".json")
            elif r.source=="qlib":
                p=ROOT/"local"/(r.sym+".npy")
            elif r.source=="rates":
                p=CACHE/"funding"/(r.sym+".json")
            else:
                p=path(r.sym,r.period,r.source)
            if p not in seen:
                seen[p]=sha(p)
            assert seen[p]==r.sha256,p
    print("Verified",len(seen),"distinct original research inputs including Qlib aggregates",flush=True)


if __name__=="__main__":
    check()
