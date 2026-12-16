"""Record link and symbol checks for possible public data sources."""
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import requests

ROOT=Path(__file__).resolve().parent
ARCHIVE="https://public.bybit.com/kline_for_metatrader4/"
OKX="https://www.okx.com/api/v5/market/history-candles"


def probe():
    started=datetime.now(timezone.utc).isoformat()
    x=requests.get(ARCHIVE,timeout=12)
    x.raise_for_status()
    out={"checked_at":started,"bybit_url":x.url,"bybit_sha256":sha256(x.content).hexdigest(),
         "bybit_archive_symbols":sorted(re.findall(r'href="([A-Z0-9]+)/"',x.text))}
    for symbol in ['FIGHT','BTC']:
        r=requests.get(OKX,params=dict(instId=symbol+'-USDT-SWAP',bar='5m',limit=300),timeout=12)
        r.raise_for_status()
        t=r.json()
        out[symbol]=dict(url=r.url,code=t['code'],message=t['msg'],rows=len(t['data']),
                         sha256=sha256(r.content).hexdigest())
    return out


if __name__=='__main__':
    report=probe()
    print(len(report['bybit_archive_symbols']),report['FIGHT'],report['BTC'])
    target=ROOT/'availability.json'
    if not target.exists():
        target.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
