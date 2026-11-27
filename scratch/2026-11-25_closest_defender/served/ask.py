"""One request to stats.nba.com (or cdn.nba.com), saved to disk, never asked twice.

    from ask import get, defaults
    body = get("shooter_2015_band_0-2", "leaguedashplayerptshot", params)

Rules kept here (the brief's house rules):
    - one request at a time, at least SPACING seconds after this folder's last request;
    - a hard deadline of 120 seconds (openrapm.data.dashboards.answer_within); on a timeout the process exits,
      because a process whose connection has gone dead stalls for good;
    - every answer is saved as raw/<name>.json with the URL, the status code and the body text, errors included,
      so a name is never asked twice;
    - a running count in requests.csv, and a hard stop at CAP requests.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
LOG = HERE / "requests.csv"
STAMP = HERE / "last_request.txt"
CAP = 250
SPACING = 2.6

sys.path.insert(0, str(HERE.parents[2] / "src"))


def count() -> int:
    if not LOG.exists():
        return 0
    with open(LOG, encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def defaults(endpoint_class: str, **kw) -> dict:
    """The parameter dict nba_api would send for `endpoint_class` (module.Class), with no request made."""
    from nba_api.stats import endpoints
    module, cls = endpoint_class.split(".")
    ep = getattr(getattr(endpoints, module), cls)(get_request=False, **kw)
    return {k: ("" if v is None else v) for k, v in ep.parameters.items()}


def load(name: str):
    path = RAW / f"{name}.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    try:
        return json.loads(saved["text"])
    except Exception:
        return {"_error": saved.get("text", "")[:2000], "_status": saved.get("status")}


def get(name: str, endpoint: str, params: dict, cdn_url: str | None = None):
    """The saved answer for `name`, or ask once and save it.  Returns the parsed JSON, or {'_error': ...}."""
    RAW.mkdir(parents=True, exist_ok=True)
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
        if cdn_url and cdn_url.startswith("live:"):      # nba_api's own live client and headers
            from nba_api.live.nba.library.http import NBALiveHTTP
            r = NBALiveHTTP().send_api_request(endpoint=cdn_url[5:], parameters={}, timeout=60)
            return r.get_url(), r._status_code, r.get_response()
        if cdn_url:
            import requests
            r = requests.get(cdn_url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            return r.url, r.status_code, r.text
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
    with open(RAW / f"{name}.json", "w", encoding="utf-8") as f:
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


def table(body, index: int = 0, name: str | None = None):
    """A result set of a legacy answer as a DataFrame (by position, or by name)."""
    import pandas as pd
    if body is None or "_error" in body:
        return None
    sets = body.get("resultSets", body.get("resultSet"))
    if isinstance(sets, dict):
        sets = [sets]
    if not sets:
        return None
    if name is not None:
        sets = [s for s in sets if s.get("name") == name]
        if not sets:
            return None
        s = sets[0]
    else:
        s = sets[index]
    return pd.DataFrame(s["rowSet"], columns=s["headers"])
