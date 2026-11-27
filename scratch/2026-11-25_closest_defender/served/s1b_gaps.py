"""Where the bands miss shots (2025-26, 2026-27): by game, by three or two, makes and misses (saved answers only)."""
import sys

import pandas as pd

from ask import load, table
from truth import BANDS, DATES, box

sys.stdout.reconfigure(encoding="utf-8")
for season in [2014, 2026, 2027]:
    bx = box(season, DATES[season])
    tot = table(load(f"shooter_{season}_all"))
    parts = [table(load(f"shooter_{season}_band_{b.split(' ')[0]}")) for b in BANDS]
    bands = pd.concat(parts).groupby("PLAYER_ID")[["FGA", "FGM", "FG3A", "FG3M"]].sum()
    t = tot.set_index("PLAYER_ID")[["FGA", "FGM", "FG3A", "FG3M"]]
    gap = t.sub(bands, fill_value=0)
    gap = gap[(gap != 0).any(axis=1)].reset_index().merge(bx[["PLAYER_ID", "GAME_ID", "FGA"]].rename(columns={"FGA": "box_FGA"}), on="PLAYER_ID")
    print(season, "shots in the all-shots table but in no band:", gap[["FGA", "FGM", "FG3A", "FG3M"]].sum().to_dict())
    print(gap.groupby("GAME_ID")[["FGA", "FGM", "FG3A", "FG3M"]].sum().to_string())
    miss = bx.merge(t, left_on="PLAYER_ID", right_index=True, how="left", suffixes=("", "_all"))
    miss = miss[miss["FGA"] != miss["FGA_all"].fillna(0)]
    print(season, "players whose all-shots table differs from the box score:")
    print(miss[["GAME_ID", "PLAYER_ID", "PLAYER_NAME", "FGA", "FGA_all", "FGM", "FGM_all"]].to_string())
