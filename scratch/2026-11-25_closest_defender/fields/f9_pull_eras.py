"""Probe of two later tracking eras: dribbles and touch time per quarter, every range asked, on 2 dates of 2018-19
(Second Spectrum) and 2 dates of 2025-26 (today's provider).  8 ranges x 4 quarters x 4 dates = 128 requests.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f9_pull_eras.py dates
    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f9_pull_eras.py pull

Dates: in each season the date with the most games in December and the one with the most in February.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ask import count, get  # noqa: E402

DRIBBLE = {"d0": "0 Dribbles", "d1": "1 Dribble", "d2": "2 Dribbles", "d3_6": "3-6 Dribbles", "d7p": "7+ Dribbles"}
TOUCH = {"t_lt2": "Touch < 2 Seconds", "t2_6": "Touch 2-6 Seconds", "t6p": "Touch 6+ Seconds"}
SEASONS = {2019: "2018-19", 2026: "2025-26"}


def dates(season):
    from openrapm.data.config import load_config
    from openrapm.data.ingest import load_gamelog
    gl = load_gamelog(season, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    d = pd.to_datetime(gl.GAME_DATE)
    n = d.value_counts().sort_index()
    out = []
    for month in (12, 2):
        m = n[n.index.month == month]
        out.append(m.idxmax().strftime("%Y-%m-%d"))
    return out


def params(season, date, period, **extra):
    from nba_api.stats.endpoints import leaguedashplayerptshot as m
    d = pd.to_datetime(date).strftime("%m/%d/%Y")
    ep = m.LeagueDashPlayerPtShot(get_request=False, season=SEASONS[season], per_mode_simple="Totals",
                                  season_type_all_star="Regular Season", date_from_nullable=d, date_to_nullable=d,
                                  period_nullable=period, **extra)
    return {k: ("" if v is None else v) for k, v in ep.parameters.items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    what = sys.argv[1]
    chosen = {s: dates(s) for s in SEASONS}
    print(chosen, flush=True)
    if what != "pull":
        return
    for season, ds in chosen.items():
        for date in ds:
            for q in "1234":
                for k, v in DRIBBLE.items():
                    get(f"{season}/{date}/dribble__{k}_q{q}", "leaguedashplayerptshot",
                        params(season, date, q, dribble_range_nullable=v))
                for k, v in TOUCH.items():
                    get(f"{season}/{date}/touch__{k}_q{q}", "leaguedashplayerptshot",
                        params(season, date, q, touch_time_range_nullable=v))
            print(f"{season} {date} done, {count()} requests so far", flush=True)
    print(f"total requests: {count()}")


if __name__ == "__main__":
    main()
