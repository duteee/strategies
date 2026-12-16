"""Re-hash the locally frozen v4 design, data and model chain. No deserialization of accounts."""
from pathlib import Path
import json

from check_frozen import check_lock, CACHE

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("protocol", "diagnostic_plan", "method", "history", "history_models", "recent",
         "recent_models", "validation", "evaluation")


def check():
    files, membership = {}, {}
    for name in NAMES:
        files[name], membership[name] = check_lock(ROOT / (name + ".sha256"))
        if not files[name]["count"] or files[name]["mismatches"]:
            raise ValueError(f"Failed local manifest {name}: {files[name]['mismatches']}")
    anchors = {ROOT / (k + ".sha256") for k in NAMES[2:-1]}
    anchors |= {ROOT / "qa" / k for k in ("funding_scan.json", "funding_exceptions.csv")}
    if not anchors <= membership["evaluation"]:
        raise ValueError("Evaluation lock is missing one or more expected inputs")
    return {"locks": files, "unique_files": len(CACHE), "unique_bytes": sum(k[1] for k in CACHE)}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
