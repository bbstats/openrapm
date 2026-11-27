"""Download the 636 movement archives one at a time, resumable, each checked against its git blob sha1.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/movement/download.py
"""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = Path("A:/code/spmm/data/tracking/movement_7z")
BASE = "https://raw.githubusercontent.com/sealneaward/nba-movement-data/master/"


def blob_sha(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def ok(p: Path, sha: str, size: int) -> bool:
    if not p.exists() or p.stat().st_size != size:
        return False
    return blob_sha(p.read_bytes()) == sha


def main():
    man = json.load(open(HERE / "manifest.json", encoding="utf-8"))
    DEST.mkdir(parents=True, exist_ok=True)
    done = bad = 0
    t0 = time.time()
    for k, f in enumerate(man):
        name = f["path"].split("/")[-1]
        p = DEST / name
        if ok(p, f["sha"], f["size"]):
            done += 1
            continue
        for attempt in range(4):
            try:
                with urllib.request.urlopen(BASE + f["path"], timeout=120) as r:
                    b = r.read()
                if len(b) == f["size"] and blob_sha(b) == f["sha"]:
                    tmp = p.with_suffix(".part")
                    tmp.write_bytes(b)
                    tmp.replace(p)
                    done += 1
                    break
                print(f"  mismatch {name} attempt {attempt}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  error {name} attempt {attempt}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
        else:
            bad += 1
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(man)} done={done} bad={bad} {time.time() - t0:.0f}s", flush=True)
    print(f"FINISHED done={done} bad={bad} of {len(man)}", flush=True)
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
