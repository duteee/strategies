"""Shared V5 USD-M bookDepth source identifiers and conservative public GET limits."""
from hashlib import sha256
from pathlib import Path
from threading import Lock, local
from time import monotonic, sleep
from urllib.parse import quote
from xml.etree import ElementTree as ET
import os
import requests

ROOT = Path(__file__).resolve().parent
V3 = ROOT.parents[1] / "v3" / "depth"
EVENTS = ROOT.parent / "events.parquet"
ZIP = ROOT / "zip"
INDEX = ROOT / "index"
FIGHT = "FIGHTUSDT"
EPOCH_MS = 1719792000000
DAY = 288
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
PREFIX = "data/futures/um/daily/bookDepth/"
CDN = "https://data.binance.vision/"


def key(sym, day):
    return f"{PREFIX}{sym}/{sym}-bookDepth-{day}.zip"


def link(sym, day):
    return CDN + quote(key(sym, day), safe="/")


def digest(p):
    with Path(p).open("rb") as f:
        import hashlib
        return hashlib.file_digest(f, "sha256").hexdigest()


def safe_write(p, blob):
    p.parent.mkdir(exist_ok=True, parents=True)
    temp = p.with_name(p.name + ".part")
    temp.write_bytes(blob)
    os.replace(temp, p)


class Get:
    def __init__(self, rate):
        if not 0 < rate <= 10:
            raise ValueError("Unsupported requests per second")
        self.interval = 1. / rate
        self.lock = Lock()
        self.next_at = 0.
        self.local = local()

    def wait(self):
        while True:
            with self.lock:
                now = monotonic()
                if self.next_at <= now:
                    self.next_at = now + self.interval
                    return
                delay = self.next_at - now
            sleep(delay)

    def __call__(self, url, allow404=False):
        if not url.startswith((CDN, S3 + "/?", S3 + "?")):
            raise ValueError("Only public Binance archive URLs are supported")
        if not hasattr(self.local, "client"):
            self.local.client = requests.Session()
        for attempt in range(5):
            self.wait()
            try:
                response = self.local.client.get(url, timeout=(8, 22))
                if allow404 and response.status_code == 404:
                    return None
                if response.status_code in (418, 429):
                    with self.lock:
                        pause = max(60., float(response.headers.get("Retry-After", "60")))
                        self.next_at = max(self.next_at, monotonic()+pause)
                response.raise_for_status()
                return response.content
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                sleep(1.5 * 2**attempt)
        raise RuntimeError("No archive response")


def indexed(get, prefix, path, n=1):
    params = {"prefix": prefix, "max-keys": n}
    url = requests.Request("GET", S3, params=params).prepare().url
    b = path.read_bytes() if path.is_file() else get(url)
    doc = ET.fromstring(b)
    assert doc.findtext("{*}Prefix") == prefix
    keys = [node.text for node in doc.findall(".//{*}Key")]
    assert all(k.startswith(prefix) for k in keys) and len(keys) <= n
    if not keys:
        assert doc.findtext("{*}IsTruncated") == "false"
    if not path.is_file():
        safe_write(path, b)
    return keys, url, sha256(b).hexdigest()


def first(get, sym):
    path = INDEX / "first" / f"{sym}.xml"
    ks, url, h = indexed(get, f"{PREFIX}{sym}/", path)
    if not ks:
        return "", url, h
    day = ks[0][-14:-4]
    assert ks[0] == key(sym, day), ks[0]
    return day, url, h
