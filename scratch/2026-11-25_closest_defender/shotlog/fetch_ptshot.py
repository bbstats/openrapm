"""2014-15 shooter totals by closest-defender distance band (LeagueDashPlayerPtShot), one request at a time.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/fetch_ptshot.py

Two windows: the whole regular season, and 2014-10-28 to 2015-03-04 (the shot log's own dates).  Four bands each:
8 requests, 3 s apart, each with a 120 s hard deadline.  Every answer is saved, so nothing is asked twice.
writes  data/tracking/shotlog_agent_ptshot_2015/<window>__<band>.parquet
"""
import sys
import time
from pathlib import Path

import pandas as pd

from openrapm.data.dashboards import answer_within

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path("A:/code/spmm/data/tracking/shotlog_agent_ptshot_2015")
BANDS = ["0-2 Feet - Very Tight", "2-4 Feet - Tight", "4-6 Feet - Open", "6+ Feet - Wide Open"]
WINDOWS = {"season": (None, None), "logdates": ("10/28/2014", "03/04/2015")}


def safe(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def pull(band, d_from, d_to):
    from nba_api.stats.endpoints import leaguedashplayerptshot
    kw = dict(season="2014-15", season_type_all_star="Regular Season", per_mode_simple="Totals",
              close_def_dist_range_nullable=band, timeout=60)
    if d_from:
        kw["date_from_nullable"] = d_from
        kw["date_to_nullable"] = d_to
    return leaguedashplayerptshot.LeagueDashPlayerPtShot(**kw).get_data_frames()[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    asked = 0
    for window, (d_from, d_to) in WINDOWS.items():
        for band in BANDS:
            path = OUT / f"{window}__{safe(band)}.parquet"
            if path.exists():
                continue
            if asked:
                time.sleep(3)
            asked += 1
            try:
                df = answer_within(120, lambda: pull(band, d_from, d_to))
            except Exception as error:
                print(f"FAILED {window} {band}: {error!r}", flush=True)
                continue
            df.assign(window=window, band=band).to_parquet(path, index=False)
            print(f"{window} {band}: {len(df)} rows, FGA {df.FGA.sum()}", flush=True)
    print(f"done, {asked} requests")


if __name__ == "__main__":
    main()
