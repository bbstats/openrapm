"""Stage 2b: the band crossed with Period=1 in the other test seasons (2013-14, 2018-19, 2026-27), checked against the
play-by-play's first-quarter attempts player by player.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s2b_period_eras.py [--ask]
"""
import sys

import pandas as pd

from ask import get, load, table
from s1_shooter_bands import shooter_params
from s2_filters import safe
from truth import BANDS, DATES, pbp_by_period

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv
rows = []
for season in (2014, 2015, 2019, 2026, 2027):
    parts = []
    for b in BANDS:
        name = f"shooter_{season}_p1_{safe(b)}"
        body = get(name, "leaguedashplayerptshot", shooter_params(season, DATES[season], CloseDefDistRange=b, Period=1)) \
            if ASK else load(name)
        parts.append(table(body).set_index("PLAYER_ID")["FGA"])
    s = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
    per = pbp_by_period(season, DATES[season])
    q1 = per[per.period == 1].groupby("PLAYER_ID")["FGA"].sum()
    from truth import box
    bx = box(season, DATES[season])
    have = set(per.GAME_ID)
    keep = set(bx[bx.GAME_ID.isin(have)].PLAYER_ID)
    j = pd.concat([s.rename("bands"), q1.rename("pbp")], axis=1).fillna(0)
    j = j[j.index.isin(keep)]
    rows.append(dict(season=season, players=len(j), players_equal=int((j.bands == j.pbp).sum()),
                     bands_Q1_FGA=int(j.bands.sum()), pbp_Q1_FGA=int(j.pbp.sum()),
                     players_over=int((j.bands > j.pbp).sum())))
res = pd.DataFrame(rows)
print(res.to_string())
res.to_csv("A:/code/spmm/scratch/2026-11-25_closest_defender/served/s2b_period_eras.csv", index=False)
