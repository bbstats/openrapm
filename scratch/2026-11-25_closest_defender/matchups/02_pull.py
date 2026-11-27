"""The stats.nba.com pulls of this slice, capped at 150 requests in all (counted in requests.log).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/matchups/02_pull.py

Per date (13 dates of 2026-27, one game per player a date):
    LeagueDashPtDefend, defense_category in Overall, 3 Pointers, 2 Pointers, Less Than 6Ft (closest-defender counts)
    LeagueDashPlayerPtShot, close_def_dist_range_nullable in the four bands (shooter's attempts by band)
Season totals, 2018 to 2026 regular season: LeagueDashPlayerPtShot by the four bands.

Every answer is written to data/tracking/closest_defender_matchups/<kind>/<key>.parquet before the next request, so
a rerun asks nothing twice.  One request at a time, 3 seconds apart, each under answer_within(120).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "A:/code/spmm/src")
sys.stdout.reconfigure(encoding="utf-8")
from openrapm.data.dashboards import answer_within  # noqa: E402

OUT = Path("A:/code/spmm/data/tracking/closest_defender_matchups")
LOG = Path("A:/code/spmm/scratch/2026-11-25_closest_defender/matchups/requests.log")
CAP = 150
DATES = ["2026-11-02", "2026-11-04", "2026-10-23", "2026-10-28", "2026-10-21", "2026-10-30", "2026-11-11",
         "2026-11-23", "2026-10-26", "2026-11-06", "2026-11-13", "2026-11-15", "2026-11-20"]
ZONES = ["Overall", "3 Pointers", "2 Pointers", "Less Than 6Ft"]
BANDS = ["0-2 Feet - Very Tight", "2-4 Feet - Tight", "4-6 Feet - Open", "6+ Feet - Wide Open"]


def safe(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def season_str(season: int) -> str:
    return f"{season - 1}-{str(season)[-2:]}"


def used() -> int:
    if not LOG.exists():
        return 0
    return sum(1 for line in LOG.read_text(encoding="utf-8").splitlines() if line.strip())


def ask_defend(season: int, zone: str, date: str | None):
    from nba_api.stats.endpoints import leaguedashptdefend
    kw = dict(season=season_str(season), season_type_all_star="Regular Season", per_mode_simple="Totals",
              defense_category=zone, timeout=60)
    if date:
        d = pd.to_datetime(date).strftime("%m/%d/%Y")
        kw.update(date_from_nullable=d, date_to_nullable=d)
    return leaguedashptdefend.LeagueDashPtDefend(**kw).get_data_frames()[0]


def ask_shot(season: int, band: str, date: str | None):
    from nba_api.stats.endpoints import leaguedashplayerptshot
    kw = dict(season=season_str(season), season_type_all_star="Regular Season", per_mode_simple="Totals",
              close_def_dist_range_nullable=band, timeout=60)
    if date:
        d = pd.to_datetime(date).strftime("%m/%d/%Y")
        kw.update(date_from_nullable=d, date_to_nullable=d)
    return leaguedashplayerptshot.LeagueDashPlayerPtShot(**kw).get_data_frames()[0]


def get(path: Path, ask, what: str) -> bool:
    if path.exists():
        return True
    for attempt in range(2):
        if used() >= CAP:
            print("cap reached; stopping", flush=True)
            raise SystemExit(0)
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{what}\tattempt {attempt + 1}\n")
        try:
            frame = answer_within(120, ask)
            frame = frame.astype({c: str for c in frame.columns if frame[c].dtype == object})
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
            print(f"ok {what}: {len(frame)} rows ({used()} requests used)", flush=True)
            time.sleep(3)
            return True
        except Exception as error:   # noqa: BLE001
            print(f"failed {what}: {error!r}", flush=True)
            time.sleep(10)
    return False


def main():
    jobs = []
    for date in DATES:
        for zone in ZONES:
            jobs.append((OUT / "defend_date" / f"{date}__{safe(zone)}.parquet",
                         (lambda z=zone, d=date: ask_defend(2027, z, d)), f"defend {date} {zone}"))
        for band in BANDS:
            jobs.append((OUT / "shot_date" / f"{date}__{safe(band)}.parquet",
                         (lambda b=band, d=date: ask_shot(2027, b, d)), f"shot {date} {band}"))
    for season in range(2018, 2027):
        for band in BANDS:
            jobs.append((OUT / "shot_season" / f"{season}__{safe(band)}.parquet",
                         (lambda b=band, s=season: ask_shot(s, b, None)), f"shot season {season} {band}"))
    print(f"{len(jobs)} files wanted, {used()} requests already used", flush=True)
    fails = [what for path, ask, what in jobs if not get(path, ask, what)]
    print("done; failed:", fails, flush=True)


if __name__ == "__main__":
    main()
