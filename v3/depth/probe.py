"""Check public archive availability and retain raw catalog responses for audit."""
from pathlib import Path
import hashlib
import io
import json
import time
import zipfile
from xml.etree import ElementTree as ET

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
CATALOG = HERE/"catalog"
STORE = HERE/"zip"
ENDPOINT = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BASE = "https://data.binance.vision/data/futures/um/"


def probe():
    CATALOG.mkdir(exist_ok=True)
    STORE.mkdir(exist_ok=True)
    s = requests.Session()
    listings = {}
    for prefix, file in [("data/futures/","futures_root"),("data/futures/um/","um_root")]:
        r=s.get(ENDPOINT,params={"prefix":prefix,"delimiter":"/"},timeout=20)
        r.raise_for_status()
        (CATALOG/(file+".xml")).write_bytes(r.content)
        if ET.fromstring(r.content).findtext("{*}IsTruncated")!="false":
            raise ValueError("Truncated public archive catalog")
        time.sleep(.25)
    for interval in ("daily", "monthly"):
        for field in ("", "liquidationSnapshot", "forceOrder", "liquidationOrders"):
            prefix = f"data/futures/um/{interval}/" + (field + "/" if field else "")
            r = s.get(ENDPOINT, params={"prefix":prefix, "delimiter":"/"}, timeout=20)
            r.raise_for_status()
            x = ET.fromstring(r.content)
            path = CATALOG/f"{interval}-{field or 'all'}.xml"
            path.write_bytes(r.content)
            listings[prefix] = dict(url=r.url, retrieved=r.headers.get("Date"), status=r.status_code,
                                prefixes=[e.text for e in x.findall('.//{*}CommonPrefixes/{*}Prefix')],
                                contents=len(x.findall('.//{*}Contents')), truncated=x.findtext('{*}IsTruncated'))
            print(prefix, len(listings[prefix]["prefixes"]), flush=True)
            time.sleep(.25)
    examples = []
    for kind, symbol, day in (("bookDepth","BTCUSDT","2024-07-01"), ("bookDepth","FIGHTUSDT","2026-11-29"),
                              ("bookDepth","FIGHTUSDT","2026-12-13"), ("liquidationSnapshot","BTCUSDT","2024-07-01"),
                              ("liquidationSnapshot","FIGHTUSDT","2026-11-29")):
        name = f"{symbol}-{kind}-{day}.zip"
        r = s.get(f"{BASE}daily/{kind}/{symbol}/{name}", timeout=20)
        row = dict(url=r.url, retrieved=r.headers.get("Date"), status=r.status_code)
        if r.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                assert len(z.namelist()) == 1 and not z.testzip()
                df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
            row.update(size=len(r.content), sha256=hashlib.sha256(r.content).hexdigest(),
                       rows=len(df), fields=list(df), head=df.head(2).to_dict("records"))
            (STORE/name).write_bytes(r.content)
            if kind=="bookDepth":
                stamps=pd.to_datetime(df["timestamp"],utc=True).drop_duplicates().sort_values()
                row.update(first=str(stamps.iloc[0]),last=str(stamps.iloc[-1]),ticks=len(stamps),
                           median_gap_s=float(stamps.diff().dt.total_seconds().median()),
                           pct=df.percentage.unique().tolist())
        else:
            row["error"]=r.text[:180]
        print(row, flush=True)
        examples.append(row)
        time.sleep(.25)
    (CATALOG/"probe.json").write_text(json.dumps(dict(listings=listings,examples=examples),ensure_ascii=False,indent=2),
                                      encoding="utf-8")


if __name__ == "__main__":
    probe()
