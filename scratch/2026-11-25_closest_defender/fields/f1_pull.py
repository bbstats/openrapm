"""The site's own per-quarter counts of dribbles and touch time on three 2014-15 dates, to compare with the log.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f1_pull.py

Dates: 2014-12-05 (12 games), 2015-01-16 (13), 2015-02-25 (12), each with 99.9 to 100% of its attempts in the log.
Per date and quarter: dribble ranges 0, 1, 2, 3-6 (7+ is the quarter's attempts less these: the served agent showed
the five ranges add up), touch under 2 s and 2-6 s (6+ s is the rest).  That is 24 requests a date, 72 in all.
Then, per date and whole game: Catch and Shoot and Pullups (6), and on the first date the seven shot-clock ranges
(7).  93 requests at most.  Every answer goes to data/tracking/fields_counts/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ask import count, get  # noqa: E402

DATES = ["2014-12-05", "2015-01-16", "2015-02-25"]
DRIBBLE = {"d0": "0 Dribbles", "d1": "1 Dribble", "d2": "2 Dribbles", "d3_6": "3-6 Dribbles"}
TOUCH = {"t_lt2": "Touch < 2 Seconds", "t2_6": "Touch 2-6 Seconds"}
GENERAL = {"cns": "Catch and Shoot", "pullup": "Pullups"}
CLOCK = {"c24_22": "24-22", "c22_18": "22-18 Very Early", "c18_15": "18-15 Early", "c15_7": "15-7 Average",
         "c7_4": "7-4 Late", "c4_0": "4-0 Very Late", "c_off": "ShotClock Off"}


def params(date, period="", **extra):
    from nba_api.stats.endpoints import leaguedashplayerptshot as m
    d = pd.to_datetime(date).strftime("%m/%d/%Y")
    ep = m.LeagueDashPlayerPtShot(get_request=False, season="2014-15", per_mode_simple="Totals",
                                  season_type_all_star="Regular Season", date_from_nullable=d, date_to_nullable=d,
                                  period_nullable=period, **extra)
    return {k: ("" if v is None else v) for k, v in ep.parameters.items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for date in DATES:
        for q in "1234":
            for k, v in DRIBBLE.items():
                get(f"2015/{date}/dribble__{k}_q{q}", "leaguedashplayerptshot",
                    params(date, q, dribble_range_nullable=v))
            for k, v in TOUCH.items():
                get(f"2015/{date}/touch__{k}_q{q}", "leaguedashplayerptshot",
                    params(date, q, touch_time_range_nullable=v))
        print(f"{date} quarters done, {count()} requests so far", flush=True)
    for date in DATES:
        for k, v in GENERAL.items():
            get(f"2015/{date}/general__{k}", "leaguedashplayerptshot", params(date, general_range_nullable=v))
    for k, v in CLOCK.items():
        get(f"2015/{DATES[0]}/clock__{k}", "leaguedashplayerptshot", params(DATES[0], shot_clock_range_nullable=v))
    print(f"total requests: {count()}")


if __name__ == "__main__":
    main()
