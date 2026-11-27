"""What the band numbers mean: the 2014-15 shot log (per shot, true closest-defender distance) binned and compared,
player by player, with the stats site's bands for 2015-01-07 (saved answers only, no requests).

Tries both edge rules: a distance of exactly 2.0 ft in the 0-2 band (upper edge closed) or in the 2-4 band.
"""
import sys

import numpy as np
import pandas as pd

from ask import load, table
from truth import BANDS, DATES, box

sys.stdout.reconfigure(encoding="utf-8")
season, date = 2015, DATES[2015]
log = pd.read_parquet("A:/code/spmm/scratch/2026-11-25_closest_defender/shared/shotlog_2015_joined.parquet")
games = box(season, date)["GAME_ID"].unique()
log = log[log.game_id.isin(games)].copy()
bx = box(season, date)
print("games on the date:", len(games), " shots in the log:", len(log), " box FGA:", int(bx.FGA.sum()))
print("log shots by game vs box FGA by game:")
lg = log.groupby("game_id").size()
bg = bx.groupby("GAME_ID").FGA.sum()
print(pd.concat([lg.rename("log"), bg.rename("box")], axis=1).to_string())

site = {}
for b in BANDS:
    t = table(load(f"shooter_{season}_band_{b.split(' ')[0]}"))
    site[b] = t.set_index("PLAYER_ID")["FGA"]
site = pd.DataFrame(site).fillna(0)

for rule in ["upper edge in lower band (d<=2 -> 0-2)", "upper edge in upper band (d<2 -> 0-2)"]:
    edges = [-np.inf, 2, 4, 6, np.inf]
    right = rule.startswith("upper edge in lower")
    cut = pd.cut(log.def_dist, edges, right=right, labels=BANDS)
    mine = log.assign(band=cut).groupby(["shooter", "band"], observed=False).size().unstack(fill_value=0)
    full = mine.sum(axis=1)
    # only the players whose every box-score attempt is in the log
    bfa = bx.set_index("PLAYER_ID").FGA
    complete = full.index[full.values == bfa.reindex(full.index).fillna(-1).values]
    a = mine.loc[complete]
    s = site.reindex(complete).fillna(0)
    eq = (a.values == s.values).all(axis=1)
    print(f"\n{rule}: players with every shot in the log {len(complete)}; players whose 4 band counts all match: {eq.sum()}")
    print("  cells off:", int((a.values != s.values).sum()), "of", a.size, "; shots in cells off:",
          int(np.abs(a.values - s.values).sum()))
print("\nlog shots with distance exactly 2.0 / 4.0 / 6.0:",
      [(v, int((log.def_dist == v).sum())) for v in (2.0, 4.0, 6.0)])

# the shot-clock family as a second meaning check: "ShotClock Off" vs a blank shot clock in the log
clock_off = table(load(f"shooter_{season}_b0_clock_ShotClock_Off"))
print("\nband 0-2, ShotClock Off on the site:", int(clock_off.FGA.sum()) if clock_off is not None else None,
      "; log shots within 2 ft with a blank shot clock:", int(((log.def_dist < 2) & log.shot_clock.isna()).sum()),
      "with <=2:", int(((log.def_dist <= 2) & log.shot_clock.isna()).sum()))
