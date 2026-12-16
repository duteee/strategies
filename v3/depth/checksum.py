"""Small independent check of publisher digests, all FIGHT dates and a 1/64 audit sample."""
from hashlib import sha256
from pathlib import Path
import pandas as pd
import download as src


def todo():
    for item in src.selection().itertuples():
        name=src.bodyfile(item.sym,item.day).name
        k=int(sha256(("checksum|"+name).encode()).hexdigest(),16)
        if item.sym==src.CASE or k%64==0:
            yield item


def main():
    src.BPS=1.
    rows=[]
    for item in todo():
        name=src.bodyfile(item.sym,item.day).name
        url=src.URL+item.sym+"/"+name+".CHECKSUM"
        raw=src.get(url)
        digest="" if raw is None else raw.decode("ascii").strip().split()[0].lower()
        if digest and len(digest)!=64:
            raise ValueError(f"Unexpected digest {name}")
        rows.append(dict(tag=item.tag,sym=item.sym,day=item.day,published_sha256=digest,url=url))
    pd.DataFrame(rows).to_csv(src.ROOT/"publisher_checks.csv",index=False)
    print("Publisher sample",len(rows))


def verify():
    got=pd.read_csv(src.ROOT/"publisher_checks.csv",keep_default_na=False)
    manifest=pd.read_csv(src.ROOT/"manifest.csv",keep_default_na=False)
    joined=got.merge(manifest,on=["tag","sym","day"],validate="1:1")
    assert len(joined)==len(got)==len(list(todo()))
    assert (joined.sym.eq(src.CASE)).sum()==manifest.sym.eq(src.CASE).sum()
    matched=joined.sha256.eq(joined.published_sha256) & joined.sha256.ne("")
    print("Publisher SHA-256 matches",matched.sum(),"of",len(joined))
    assert matched.all(),joined.loc[~matched,["sym","day","status"]]


if __name__=="__main__":
    main()
    if (src.ROOT/"manifest.csv").is_file():
        verify()
