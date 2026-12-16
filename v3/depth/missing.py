"""Recheck missing depth files against the public S3 listing, independent of CDN 404."""
import json
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
import requests
import pandas as pd
from probe import ENDPOINT, CATALOG
import download as src


def check():
    src.BPS = 1.
    paths=[src.ROOT/f for f in ("manifest.csv","prior_manifest.csv")]
    paths=[f if f.is_file() else f.with_name(f.name.replace("manifest","progress")) for f in paths]
    records=pd.concat([pd.read_csv(f) for f in paths])
    missing=records.loc[records.status.eq("not_archived")]
    dest=CATALOG/"missing.json"
    findings=json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
    for r in missing.itertuples():
        prefix=urlsplit(r.url).path.lstrip("/")
        if prefix not in findings:
            url=requests.Request("GET",ENDPOINT,params={"prefix":prefix}).prepare().url
            text=src.get(url)
            root=ET.fromstring(text)
            keys=[k.text for k in root.findall(".//{*}Key")]
            assert root.findtext("{*}IsTruncated")=="false" and prefix not in keys, (prefix,keys)
            findings[prefix]={"url":url,"xml":text.decode("utf-8")}
            dest.write_text(json.dumps(findings,ensure_ascii=False,indent=1),encoding="utf-8")
    print("Confirmed missing",len(missing),"final" if all("manifest" in f.name for f in paths) else "interim")


if __name__=="__main__":
    check()
