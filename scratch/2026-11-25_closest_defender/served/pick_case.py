"""Pick a player-game per season with every band nonzero (saved stage-1 answers; no requests)."""
import sys

import pandas as pd

from ask import load, table
from truth import BANDS, DATES, box

sys.stdout.reconfigure(encoding="utf-8")
for season in DATES:
    site = pd.DataFrame({b.split(" ")[0]: table(load(f"shooter_{season}_band_{b.split(' ')[0]}")).set_index("PLAYER_ID")["FGA"]
                         for b in BANDS}).fillna(0)
    bx = box(season, DATES[season]).set_index("PLAYER_ID")
    site = site.join(bx[["PLAYER_NAME", "TEAM_ID", "GAME_ID", "FGA"]])
    site = site[(site[[b.split(" ")[0] for b in BANDS]] >= 2).all(axis=1)]
    site = site[site[[b.split(" ")[0] for b in BANDS]].sum(axis=1) == site.FGA]
    print(season, site.sort_values("FGA", ascending=False).head(3).to_string())
