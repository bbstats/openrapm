"""The wing-defense study's player-season table, 2018-2026: every player with who he guarded (from the league's
season-total matchup tables), his defensive box and hustle rates, and the published rating with its parts.

Description only: the matchup totals cover the whole regular season, so nothing here is scored on held-back games.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/01_build_table.py

Writes outputs/wing_defense/player_seasons.parquet.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm.commands.console import use_utf8  # noqa: E402

use_utf8()
frames = []
for season in wd.MATCHUP_SEASONS:
    players = wd.player_seasons(season)
    assignment = wd.assignment_from_season_totals(season, players)
    frame = players.join(assignment)
    frames.append(frame.reset_index().rename(columns={"index": "player_id"}))
    regular = frame[frame.poss_def >= 1000]
    print(f"{season}: {len(frame)} players, {len(regular)} with 1,000 defensive possessions; matchup possessions over "
          f"defensive possessions {np.nanmedian(regular.matchup_poss / regular.poss_def):.3f}; top share mean "
          f"{regular.top_share.mean():.3f} sd {regular.top_share.std():.3f}", flush=True)
table = pd.concat(frames, ignore_index=True)
wd.OUT.mkdir(parents=True, exist_ok=True)
table.to_parquet(wd.OUT / "player_seasons.parquet", index=False)
check = table[table.poss_def >= 1000]
print("rating_def minus (prior_def + u_def), largest:", float((check.rating_def - check.prior_def - check.u_def).abs().max()))
print(check[["rating_def", "prior_def", "u_def", "box_adj_def"]].describe().round(3))
print(check[["rating_def", "prior_def", "u_def", "box_adj_def"]].corr().round(3))
