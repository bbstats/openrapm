"""The mechanism across seasons, inside one player: in the seasons he spent more of his matchup possessions on top
creators, did he get fewer steals, blocks or deflections than in his other seasons?

Season totals of the matchups, regular seasons 2018-2026 (outputs/wing_defense/player_seasons.parquet), players with
500 or more defensive possessions in the season.  Each rate on the top-creator share with a level for every player and
every season, weighted by defensive possessions, standard errors by player.  Description (season totals), no rating
is scored.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/12_within_player.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wd  # noqa: E402

from openrapm.commands.console import use_utf8  # noqa: E402

spec = importlib.util.spec_from_file_location("mechanism", HERE / "11_mechanism.py")
mechanism = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mechanism)

use_utf8()
pd.set_option("display.width", 250)
table = pd.read_parquet(wd.OUT / "player_seasons.parquet")
table = table[(table.poss_def >= 500) & table.top_share.notna()].copy()
groups = pd.read_parquet(wd.OUT / "regulars.parquet")[["season", "player_id", "group"]]
table = table.merge(groups, on=["season", "player_id"], how="left")
seasons_each = table.groupby("player_id").season.transform("size")
table = table[seasons_each >= 2]
inside = table.groupby("player_id").top_share.transform(lambda c: c - c.mean())
print(f"player-seasons: {len(table):,} of {table.player_id.nunique():,} players with two or more seasons; the share's "
      f"spread across all {table.top_share.std():.3f}, inside a player {inside.std():.3f}")
TARGETS = ("steals_per100", "bad_pass_steals_per100", "lost_ball_steals_per100", "blocks_per100",
           "deflections_vs_league_avg", "fouls_per100", "contested_twos_vs_league_avg",
           "contested_threes_vs_league_avg", "def_rebounds_per100", "prior_def", "u_def", "rating_def", "rating_off",
           "self_creation")
out = []
for label, part in (("everyone", table), ("guards the small or the middle",
                                           table[table.group.isin(["guards the small", "guards the middle"])])):
    for target in TARGETS:
        for terms in (["top_share"], ["top_share", "height_guarded", "team_possession_share"]):
            got = mechanism.fit(part, target, terms, ["player_id", "season"], "poss_def", "player_id")
            out.append(got[got.term == "top_share"].assign(who=label, beside=", ".join(terms[1:]) or "nothing"))
result = pd.concat(out, ignore_index=True)
result["at_a_share_of_0.10_more"] = 0.10 * result.coefficient
print(result[["who", "target", "beside", "coefficient", "standard_error", "in_standard_errors",
              "at_a_share_of_0.10_more", "mean_of_target", "rows"]].round(3).to_string(index=False))
