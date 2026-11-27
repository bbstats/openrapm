"""Stage 6c: is the 2018-19 excess of defended shots over the opponents' attempts season-wide, and which seasons?
leaguedashptdefend Overall for one more date in 2017-18, 2018-19, 2019-20, 2020-21, 2022-23; and the shooter's
all-shots table on the second 2018-19 date.  Also playerdashptshotdefend for a whole season (it answered no rows by date).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s6c_defender_years.py [--ask]
"""
import sys

import pandas as pd

from ask import defaults, get, load, table
from truth import box, season_str, us_date

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv
EXTRA = {2018: "2018-01-03", 2019: "2019-02-02", 2020: "2020-01-22", 2021: "2021-01-27", 2023: "2023-01-04"}


def dparams(season, date):
    p = defaults("leaguedashptdefend.LeagueDashPtDefend", defense_category="Overall", season=season_str(season),
                 season_type_all_star="Regular Season", per_mode_simple="Totals")
    p.update(DateFrom=us_date(date), DateTo=us_date(date))
    return p


rows = []
for season, date in EXTRA.items():
    name = f"defend_{season}_{date}_Overall"
    body = get(name, "leaguedashptdefend", dparams(season, date)) if ASK else load(name)
    t = table(body)
    bx = box(season, date)
    rows.append(dict(season=season, date=date, defended_FGA=int(t.D_FGA.sum()), box_FGA=int(bx.FGA.sum()),
                     ratio=round(t.D_FGA.sum() / bx.FGA.sum(), 4), defended_FGM=int(t.D_FGM.sum()),
                     box_FGM=int(bx.FGM.sum())))
print(pd.DataFrame(rows).to_string())

p = defaults("playerdashptshotdefend.PlayerDashPtShotDefend", team_id=1610612752, player_id=1626157,
             season="2025-26", season_type_all_star="Regular Season", per_mode_simple="Totals")
body = get("shotdefend_2026_1626157_season", "playerdashptshotdefend", p) if ASK else load("shotdefend_2026_1626157_season")
for s in body.get("resultSets", []):
    print(s["name"], len(s["rowSet"]), s["headers"])
    for r in s["rowSet"]:
        print("   ", r)
