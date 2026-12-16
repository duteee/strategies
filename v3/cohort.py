"""V3 frozen 5-minute decision universe. No outcomes, predictions or accounts."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
V2=ROOT.parent/"v2"
BASE=pd.Timestamp("2024-07-01")
DAY=288
CASE="FIGHTUSDT"
TAGS=["init","train","valid","test","case"]


def get(tag):
    name="case" if tag=="case" else "events"
    panel="test" if tag=="case" else tag
    x=pd.read_parquet(V2/f"data/{panel}/{name}.parquet")
    if tag=="case":
        x=x[x.t>=(pd.Timestamp("2026-11-28")-BASE).days*DAY]
    x=x[(x.span24>=.30)&(x.run>=.25)&(x.span4>=.08)&(x.hour_amt>=3e6)].reset_index(drop=True)
    assert (x.sym.eq(CASE)==(tag=="case")).all()
    return x


def main():
    chunks=[]
    for tag in TAGS:
        x=get(tag)[["sym","t"]].copy()
        x["sym"]=x.sym.astype(str)
        x["tag"]=tag
        x["date"]=BASE+pd.to_timedelta(x.t//DAY,unit="D")
        chunks.append(x)
    z=pd.concat(chunks,ignore_index=True)
    assert not z.duplicated(["sym","t"]).any()
    z.to_parquet(ROOT/"cohort.parquet",index=False)
    print(z.groupby("tag").size())


if __name__=="__main__":
    main()
