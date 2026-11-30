"""Read-only: does Box Adj's early change hold each team's total in 2027, and what is left of made twos in the offense
ratings after it.  Each team's possession-weighted movement of the prior part and of the whole rating, offense and
defense, from the season's own stints (second_prior.team_possessions), and the correlation of offense ratings with made
twos per 100 before and after, 250+ offensive possessions.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/team_check_2027.py
"""
import sys

import numpy as np
import pandas as pd

from openrapm import second_prior
from openrapm.commands.build import season_lineup_rows
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
cfg = load_config()
D = resolve(cfg, "outputs") / "direct" / "early"
a = pd.read_parquet(D / "rated_2027_shipped.parquet").set_index("player_id")
b = pd.read_parquet(D / "rated_2027_early.parquet").set_index("player_id")
stints = season_lineup_rows(cfg, 2027)
rows = []
for side, columns in (("O", ["prior_off", "rating_off"]), ("D", ["prior_def", "rating_def"])):
    poss = second_prior.team_possessions(stints, side)
    for column in columns:
        moved = (b[column] - a[column]).reindex(poss.player_id.to_numpy()).fillna(0.0).to_numpy()
        team = (poss.assign(m=moved * poss.poss).groupby("team").m.sum() / poss.groupby("team").poss.sum())
        rows.append(dict(column=column, teams=len(team), largest_team_movement=float(team.abs().max()),
                         league_movement=float(np.average(moved, weights=poss.poss))))
print(pd.DataFrame(rows).to_string(index=False))
table = pd.read_csv(D / "table_2027.csv").set_index("player_id")
regular = table[table.poss_off >= 250]
print(f"correlation of offense rating with made twos per 100, 250+: as shipped "
      f"{regular.rating_off.corr(regular.twos_made_per100):+.3f}, with the early columns "
      f"{regular.rating_off_early.corr(regular.twos_made_per100):+.3f}")
