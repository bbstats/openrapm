"""Count the Wayback Machine's captures of the NBA's withdrawn shot-log endpoints.

Reads only the archive.org index (the CDX API), one request per endpoint, and saves each answer.
No capture bodies are downloaded and nothing is asked of stats.nba.com.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/hunt/wayback_shotlog_index.py
"""
import collections
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
OUT = HERE / "wayback"
OUT.mkdir(exist_ok=True)

ENDPOINTS = ["playerdashptshotlog", "playerdashptreboundlogs", "playerdashptshotdefend", "playerdashptshots"]


def index(endpoint):
    path = OUT / f"cdx_{endpoint}.txt"
    if not path.exists():
        url = ("https://web.archive.org/cdx/search/cdx?url=stats.nba.com/stats/" + endpoint
               + "&matchType=prefix&limit=20000&fl=timestamp,original,statuscode,length")
        with urllib.request.urlopen(url, timeout=120) as r:
            path.write_bytes(r.read())
        time.sleep(3)
    return path.read_text(encoding="utf-8").splitlines()


summary = {}
for ep in ENDPOINTS:
    rows = [line.split(" ") for line in index(ep) if line.strip()]
    ok = [r for r in rows if r[2] == "200"]
    by_season = collections.Counter()
    players = collections.defaultdict(set)
    for ts, orig, status, length in ok:
        season = re.search(r"Season=([0-9]{4}-[0-9]{2})", orig)
        pid = re.search(r"PlayerID=([0-9]+)", orig)
        s = season.group(1) if season else "none"
        by_season[s] += 1
        if pid:
            players[s].add(pid.group(1))
    status_by_month = collections.Counter((r[0][:6], r[2]) for r in rows)
    summary[ep] = {
        "captures": len(rows),
        "captures_200": len(ok),
        "captures_200_by_season": dict(by_season),
        "distinct_players_200_by_season": {s: len(v) for s, v in players.items()},
        "status_by_month": {f"{m} {st}": n for (m, st), n in sorted(status_by_month.items())},
    }
    print(ep, json.dumps(summary[ep], indent=1))

(HERE / "wayback_shotlog_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
