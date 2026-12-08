"""First description, 2018-2026 regular seasons: who takes the top-creator assignment, what their steals and blocks
look like, and how each part of the published defensive rating treats them.

Description only (season-total matchups; nothing scored on held-back games).

    .venv/Scripts/python scratch/2026-12-08_wing_defense/02_describe.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm.commands.console import use_utf8  # noqa: E402

use_utf8()
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)
table = pd.read_parquet(wd.OUT / "player_seasons.parquet")
reg = table[(table.poss_def >= 1000) & table.height_guarded.notna() & table.top_share.notna()].copy()

# position by who he guards: thirds of the height guarded within each season, weighted by defensive possessions
def thirds(group: pd.DataFrame) -> pd.Series:
    order = group.sort_values("height_guarded")
    share = order.poss_def.cumsum() / order.poss_def.sum()
    return pd.Series(np.where(share <= 1 / 3, "guards the small", np.where(share <= 2 / 3, "guards the middle",
                                                                        "guards the big")), index=order.index)
reg["group"] = pd.concat([thirds(g) for _, g in reg.groupby("season")])
GROUPS = ["guards the small", "guards the middle", "guards the big"]

print("== 1. The three groups (thirds of defensive possessions by the height of the players guarded), 2018-2026")
rows = []
for name in GROUPS:
    g = reg[reg.group == name]
    w = g.poss_def
    rows.append(dict(group=name, player_seasons=len(g), own_height=np.average(g.height_in, weights=w),
                     height_guarded=np.average(g.height_guarded, weights=w),
                     steals=np.average(g.steals_per100, weights=w), blocks=np.average(g.blocks_per100, weights=w),
                     top_share=np.average(g.top_share, weights=w), top_share_sd=g.top_share.std(),
                     rating_def_mean=np.average(g.rating_def, weights=w), rating_def_sd=g.rating_def.std(),
                     prior_def_sd=g.prior_def.std(), games_part_sd=g.u_def.std()))
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n== 2. The top 30 defensive ratings of each season, by group (270 player-seasons)")
top = reg.sort_values("rating_def", ascending=False).groupby("season").head(30)
print(top.group.value_counts().reindex(GROUPS).to_string())
print("the top 30 by the prior alone:")
print(reg.sort_values("prior_def", ascending=False).groupby("season").head(30).group.value_counts().reindex(GROUPS).to_string())
print("the top 30 by the games' part alone:")
print(reg.sort_values("u_def", ascending=False).groupby("season").head(30).group.value_counts().reindex(GROUPS).to_string())

STATS = ["steals_per100", "bad_pass_steals_per100", "lost_ball_steals_per100", "blocks_per100",
         "deflections_vs_league_avg", "contested_twos_vs_league_avg", "contested_threes_vs_league_avg",
         "fouls_per100", "def_rebounds_per100", "forced_turnovers_per100", "matchup_blocks_per100",
         "prior_def", "box_adj_def", "u_def", "rating_def", "rating_off", "self_creation", "team_possession_share"]

def correlations(frame: pd.DataFrame, trait: str) -> pd.DataFrame:
    """Each stat's correlation with the trait across player-seasons, each season centred first; then the same after
    his own height, the height he guards and his share of team possessions are taken out of both."""
    frame = frame.copy()
    out = []
    centred = frame.groupby("season")[[trait, *STATS, "height_in", "height_guarded"]].transform(lambda c: c - c.mean())
    w = frame.poss_def.to_numpy(float)
    controls = [centred.height_in, centred.height_guarded, centred.team_possession_share]
    x_res = wd.residual(centred[trait], controls, w)
    for stat in STATS:
        raw = wd.weighted_corr(centred[trait], centred[stat], w)
        if stat == "team_possession_share":
            out.append(dict(stat=stat, raw=raw, controlled=np.nan))
            continue
        y_res = wd.residual(centred[stat], controls, w)
        out.append(dict(stat=stat, raw=raw, controlled=wd.weighted_corr(x_res, y_res, w)))
    return pd.DataFrame(out).set_index("stat")

for trait in ("top_share", "creation_guarded"):
    print(f"\n== 3. Correlation of {trait} with each stat, player-seasons with 1,000 defensive possessions")
    parts = {"everyone": correlations(reg, trait)}
    for name in GROUPS:
        parts[name] = correlations(reg[reg.group == name], trait)
    print(pd.concat(parts, axis=1).round(3).to_string())

print("\n== 4. Fifths of the top-creator share inside each group and season: means")
def fifths(frame):
    frame = frame.copy()
    frame["fifth"] = frame.groupby("season").top_share.transform(lambda c: pd.qcut(c.rank(method="first"), 5, labels=False)) + 1
    cols = ["top_share", "creation_guarded", "steals_per100", "blocks_per100", "deflections_vs_league_avg",
            "fouls_per100", "prior_def", "box_adj_def", "u_def", "rating_def", "rating_off"]
    return frame.groupby("fifth").apply(lambda g: pd.Series({c: np.average(g[c].fillna(g[c].mean()), weights=g.poss_def)
                                                            for c in cols} | {"n": len(g)}), include_groups=False)
for name in GROUPS:
    print(name)
    print(fifths(reg[reg.group == name]).round(3).to_string())

print("\n== 5. The 40 player-seasons with the largest top-creator share, 2018-2026 (1,500 defensive possessions)")
show = reg[reg.poss_def >= 1500].sort_values("top_share", ascending=False).head(40)
cols = ["season", "player_name", "group", "height_in", "height_guarded", "top_share", "creation_guarded",
        "steals_per100", "blocks_per100", "prior_def", "box_adj_def", "u_def", "rating_def"]
print(show[cols].round(2).to_string(index=False))
reg.to_parquet(wd.OUT / "regulars.parquet", index=False)
