"""Per-date counts from stats.nba.com for the pinning puzzle.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/pull.py dates      # list the chosen dates
    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/pull.py 2015 [n]   # the 2014-15 dates (first n)
    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/pull.py period     # is Period honored?
    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/pull.py 2027       # 3 dates of 2026-27

Per date: the shooter's side (leaguedashplayerptshot, one date, each closest-defender band and the unfiltered
total) and the defender's side (leaguedashptdefend, one date, each defense category).  Every answer is saved under
data/tracking/pinning_counts/<season>/<date>/<kind>.json by ask.get, so the pull resumes where it stopped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ask import count, get  # noqa: E402

BANDS = {"b0_2": "0-2 Feet - Very Tight", "b2_4": "2-4 Feet - Tight", "b4_6": "4-6 Feet - Open",
         "b6p": "6+ Feet - Wide Open", "all": ""}
CATS = {"overall": "Overall", "three": "3 Pointers", "two": "2 Pointers", "lt6": "Less Than 6Ft",
        "lt10": "Less Than 10Ft", "gt15": "Greater Than 15Ft"}
N_DATES = 38
DATES_2027 = ["2026-11-18", "2026-11-23", "2026-11-20"]


def season_str(season: int) -> str:
    return f"{season - 1}-{str(season)[-2:]}"


def shot_params(season, date, band="", period="", general=""):
    from nba_api.stats.endpoints import leaguedashplayerptshot as m
    d = pd.to_datetime(date).strftime("%m/%d/%Y")
    ep = m.LeagueDashPlayerPtShot(get_request=False, season=season_str(season), per_mode_simple="Totals",
                                  season_type_all_star="Regular Season", date_from_nullable=d, date_to_nullable=d,
                                  close_def_dist_range_nullable=band, period_nullable=period,
                                  general_range_nullable=general)
    return {k: ("" if v is None else v) for k, v in ep.parameters.items()}


def defend_params(season, date, cat, period=""):
    from nba_api.stats.endpoints import leaguedashptdefend as m
    d = pd.to_datetime(date).strftime("%m/%d/%Y")
    ep = m.LeagueDashPtDefend(get_request=False, season=season_str(season), per_mode_simple="Totals",
                              season_type_all_star="Regular Season", date_from_nullable=d, date_to_nullable=d,
                              defense_category=cat, period_nullable=period)
    return {k: ("" if v is None else v) for k, v in ep.parameters.items()}


def chosen_dates() -> list[str]:
    """N_DATES dates spread over the log's span: the span cut into equal runs of dates, and in each run the date
    whose games hold the most logged attempts."""
    j = pd.read_parquet(HERE.parent / "shared" / "shotlog_2015_joined.parquet", columns=["game_id"])
    from openrapm.data.config import load_config
    from openrapm.data.ingest import load_gamelog
    gl = load_gamelog(2015, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    per = j.groupby("game_id").size().rename("n").reset_index().merge(gl, left_on="game_id", right_on="GAME_ID")
    by_date = per.groupby("GAME_DATE").n.sum().sort_index()
    runs = np.array_split(np.arange(len(by_date)), N_DATES)
    return [by_date.iloc[r].idxmax() for r in runs]


def QUARTER_DATES():
    return chosen_dates()[::4]


def INSIDE_DATES():
    return QUARTER_DATES()[::3][:4]


def pull_date(season, date, period=""):
    tag = f"_q{period}" if period else ""
    for k, band in BANDS.items():
        get(f"{season}/{date}/shot__{k}{tag}", "leaguedashplayerptshot", shot_params(season, date, band, period))
    for k, cat in CATS.items():
        get(f"{season}/{date}/defend__{k}{tag}", "leaguedashptdefend", defend_params(season, date, cat, period))


def main():
    what = sys.argv[1]
    if what == "dates":
        print(chosen_dates())
    elif what == "2015":
        dates = chosen_dates()
        if len(sys.argv) > 2:
            dates = dates[: int(sys.argv[2])]
        for i, date in enumerate(dates):
            pull_date(2015, date)
            print(f"{date} done ({i + 1}/{len(dates)}), {count()} requests so far", flush=True)
    elif what == "period":
        date = chosen_dates()[0]
        for q in ["1", "2", "3", "4"]:
            get(f"2015/{date}/shot__all_q{q}", "leaguedashplayerptshot", shot_params(2015, date, "", q))
            get(f"2015/{date}/defend__overall_q{q}", "leaguedashptdefend", defend_params(2015, date, "Overall", q))
            get(f"2015/{date}/shot__b0_2_q{q}", "leaguedashplayerptshot",
                shot_params(2015, date, BANDS["b0_2"], q))
            get(f"2015/{date}/defend__two_q{q}", "leaguedashptdefend", defend_params(2015, date, "2 Pointers", q))
    elif what == "quarters":
        # the rest of one date's per-quarter puzzle: bands 2-4 and 4-6 (6+ is the play-by-play's total less the
        # others), and the defender categories under 6, under 10, over 15 ft (threes are Overall less 2 Pointers)
        date = chosen_dates()[0]
        for q in ["1", "2", "3", "4"]:
            for k in ["b2_4", "b4_6"]:
                get(f"2015/{date}/shot__{k}_q{q}", "leaguedashplayerptshot", shot_params(2015, date, BANDS[k], q))
            for k in ["lt6", "lt10", "gt15"]:
                get(f"2015/{date}/defend__{k}_q{q}", "leaguedashptdefend", defend_params(2015, date, CATS[k], q))
    elif what == "quarters10":
        # follow-up: per-quarter counts on 10 of the 38 dates (every fourth), all four bands and five defender
        # categories (2 Pointers is Overall less 3 Pointers); then on 4 of them the bands of shots under 10 ft
        for date in QUARTER_DATES():
            for q in ["1", "2", "3", "4"]:
                for k in ["b0_2", "b2_4", "b4_6", "b6p"]:
                    get(f"2015/{date}/shot__{k}_q{q}", "leaguedashplayerptshot",
                        shot_params(2015, date, BANDS[k], q))
                for k in ["overall", "three", "lt6", "lt10", "gt15"]:
                    get(f"2015/{date}/defend__{k}_q{q}", "leaguedashptdefend", defend_params(2015, date, CATS[k], q))
            print(f"{date} quarters done, {count()} requests so far", flush=True)
        for date in INSIDE_DATES():
            for q in ["1", "2", "3", "4"]:
                for k in ["b0_2", "b2_4", "b4_6", "b6p"]:
                    get(f"2015/{date}/inside__{k}_q{q}", "leaguedashplayerptshot",
                        shot_params(2015, date, BANDS[k], q, "Less Than 10 ft"))
            print(f"{date} inside-10-ft done, {count()} requests so far", flush=True)
    elif what == "2027":
        for date in DATES_2027:
            pull_date(2027, date)
            print(f"{date} done, {count()} requests so far", flush=True)
    print(f"total requests: {count()}")


if __name__ == "__main__":
    main()
