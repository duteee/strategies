"""Read-only audit of v2 and v3 local integrity. Does not deserialize any strategy result."""
import csv
from hashlib import sha256
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
CACHE = {}


def digest(path):
    path = path.resolve()
    if not path.is_relative_to(BASE):
        raise ValueError("Path outside the research root")
    if not path.is_file():
        return None
    before = path.stat()
    key = (path, before.st_size, before.st_mtime_ns)
    if key not in CACHE:
        h = sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        after = path.stat()
        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise RuntimeError(f"File changed during verification: {path.name}")
        CACHE[key] = h.hexdigest()
    return CACHE[key]


def check_lock(lock):
    entries, mismatched, seen = [], [], set()
    for line in lock.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        pair = line.strip().split(maxsplit=1)
        expected = pair[0].lower()
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError(f"Invalid SHA256 in {lock.name}")
        target = (lock.parent / pair[1]).resolve() if len(pair) == 2 else lock.with_suffix(".md")
        if target in seen:
            raise ValueError(f"Duplicate entry in {lock.name}")
        entries.append(target)
        seen.add(target)
        if digest(target) != expected:
            mismatched.append(str(target.relative_to(BASE).as_posix()))
    return {"sha256": digest(lock), "count": len(entries), "mismatches": mismatched}, seen


def verify():
    summary, members = {}, {}
    for version in ("v2", "v3"):
        for lock in sorted((BASE / version).glob("*.sha256")):
            key = lock.relative_to(BASE).as_posix()
            summary[key], members[key] = check_lock(lock)
    panels = {}
    for tag in ("init", "train", "valid", "test"):
        directory = BASE / "v2" / "data" / tag
        quality = directory / "quality.csv"
        lock = "v3/evaluation.sha256" if tag == "test" else "v3/development.sha256"
        with quality.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        expected = {directory / (row["sym"] + ".npy"): row["sha256"] for row in rows}
        files = set(directory.glob("*.npy"))
        panels[tag] = {
            "rows": len(rows), "duplicated": len(rows) - len(expected),
            "outside_manifest": sorted(p.name for p in files - set(expected)),
            "digest_mismatch": sorted(p.name for p, d in expected.items() if digest(p) != d.lower()),
            "unlocked": sorted(p.name for p in set(expected) - members[lock]),
            "quality_locked": quality in members["v3/method.sha256"],
        }
    return {"locks": summary, "price_panels": panels,
            "unique_files": len(CACHE), "unique_bytes": sum(k[1] for k in CACHE)}


if __name__ == "__main__":
    result = verify()
    print(json.dumps(result, indent=2))
    ok = all(v["count"] and not v["mismatches"] for v in result["locks"].values())
    ok &= all(v["rows"] and v["quality_locked"] and not any(v[k] for k in
              ("duplicated", "outside_manifest", "digest_mismatch", "unlocked"))
              for v in result["price_panels"].values())
    raise SystemExit(0 if ok else 1)
