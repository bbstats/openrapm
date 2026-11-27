"""One request to stats.nba.com, saved to disk, never asked twice (the brief's house rules, and this job's: at most
100 requests, at least 4 seconds apart, none between 5:55 AM and 6:25 AM local time).

    from ask import get, table
    body = get("2015/2014-12-05/dribble__0_q1", "leaguedashplayerptshot", params)

    - the clock is checked before every request; inside 5:55 to 6:25 AM the process waits until 6:25 AM;
    - a hard deadline of 120 seconds (openrapm.data.dashboards.answer_within); on a timeout the process exits;
    - every answer is saved under data/tracking/fields_counts/<name>.json (a download folder; nothing runs from it);
    - a running count in requests.csv here, and a hard stop at CAP requests.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "data" / "tracking" / "fields_counts"
LOG = HERE / "requests.csv"
STAMP = HERE / "last_request.txt"
CAP = 225          # 100 for the first task, 140 more for the follow-up (2026-11-27)
SPACING = 4.5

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


def wait_out_morning_job() -> None:
    while True:
        now = dt.datetime.now()
        start = now.replace(hour=5, minute=55, second=0, microsecond=0)
        end = now.replace(hour=6, minute=25, second=0, microsecond=0)
        if start <= now < end:
            print(f"  {now:%I:%M %p}: the morning job's window; waiting until 6:25 AM", flush=True)
            time.sleep(min(60.0, (end - now).total_seconds() + 1))
            continue
        return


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
    wait_out_morning_job()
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
