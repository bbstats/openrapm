"""One request to stats.nba.com, saved to disk, never asked twice (the brief's house rules).

    from ask import get, table
    body = get("2015/2014-11-05/shot__0-2", "leaguedashplayerptshot", params)

    - one request at a time, at least SPACING seconds after this folder's last request;
    - a hard deadline of 120 seconds (openrapm.data.dashboards.answer_within); on a timeout the process exits,
      because a process whose connection has gone dead stalls for good;
    - every answer is saved under data/tracking/pinning_counts/<name>.json (a download folder; nothing runs from it),
      errors included, so a name is never asked twice;
    - a running count in requests.csv here, and a hard stop at CAP requests.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "data" / "tracking" / "pinning_counts"
LOG = HERE / "requests.csv"
STAMP = HERE / "last_request.txt"
CAP = 937          # 500 for the first task, 450 more for the follow-up (2026-11-26)
SPACING = 2.5

sys.path.insert(0, str(ROOT / "src"))


def count() -> int:
    if not LOG.exists():
        return 0
    with open(LOG, encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def path_of(name: str) -> Path:
    return RAW / f"{name}.json"


def load(name: str):
    path = path_of(name)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    try:
        return json.loads(saved["text"])
    except Exception:
        return {"_error": str(saved.get("text", ""))[:2000], "_status": saved.get("status")}


def get(name: str, endpoint: str, params: dict):
    """The saved answer for `name`, or ask once and save it.  Returns the parsed JSON, or {'_error': ...}."""
    cached = load(name)
    if cached is not None:
        return cached
    n = count()
    if n >= CAP:
        raise SystemExit(f"request cap {CAP} reached")
    if STAMP.exists():
        wait = float(STAMP.read_text()) + SPACING - time.time()
        if wait > 0:
            time.sleep(wait)
    from openrapm.data.dashboards import answer_within

    def ask():
        from nba_api.stats.library.http import NBAStatsHTTP
        r = NBAStatsHTTP().send_api_request(endpoint=endpoint, parameters=dict(params), timeout=60)
        return r.get_url(), r._status_code, r.get_response()

    t0 = time.time()
    try:
        url, status, text = answer_within(120, ask)
    except TimeoutError:
        STAMP.write_text(str(time.time()))
        _log(n + 1, name, endpoint, params, "TIMEOUT", 0, time.time() - t0)
        raise SystemExit(f"{name}: no answer in 120 s; stopping this process (start a fresh one)")
    except Exception as error:
        url, status, text = None, "EXC", f"{type(error).__name__}: {error}"
    STAMP.write_text(str(time.time()))
    if status == "EXC" or str(status) != "200":
        _log(n + 1, name, endpoint, params, status, len(text or ""), time.time() - t0)
        print(f"  not saved (status {status}): {str(text)[:300]}", flush=True)
        return {"_error": str(text)[:2000], "_status": status}
    out = path_of(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"name": name, "endpoint": endpoint, "params": params, "url": url, "status": status,
                   "asked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "text": text}, f)
    _log(n + 1, name, endpoint, params, status, len(text or ""), time.time() - t0)
    return load(name)


def _log(n, name, endpoint, params, status, size, secs):
    new = not LOG.exists()
    with open(LOG, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["n", "time", "name", "endpoint", "status", "bytes", "seconds", "params"])
        w.writerow([n, time.strftime("%Y-%m-%d %H:%M:%S"), name, endpoint, status, size, f"{secs:.1f}",
                    json.dumps(params)])
    print(f"  [{n}] {name}: {status}, {size} bytes, {secs:.1f}s", flush=True)


def table(body, index: int = 0):
    """A result set of a legacy answer as a DataFrame."""
    import pandas as pd
    if body is None or "_error" in body:
        return None
    sets = body.get("resultSets", body.get("resultSet"))
    if isinstance(sets, dict):
        sets = [sets]
    if not sets:
        return None
    s = sets[index]
    return pd.DataFrame(s["rowSet"], columns=s["headers"])
