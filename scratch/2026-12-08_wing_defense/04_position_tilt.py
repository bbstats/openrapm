"""Is the tilt of defensive ratings toward big men in the games themselves, or only in the box score?

Three readings, each by position group:
  A. the published defensive rating, its prior and its games' part;
  B. plain RAPM with no prior (03_plain_rapm.py), which reads no steal, block or rebound;
  C. the games' own level for each group: the shipped ridge with a group flag as the only "prior", its scale free, so
     the season's games set how many points per 100 a lineup allows for each player of the group it holds, with
     every player still free to differ from his group (penalty 13,037).

Groups: 2018-2026 by the height of the players he guarded (thirds of defensive possessions, 02_describe.py); every
season 1997-2026 by his own height (thirds of defensive possessions within the season).

    .venv/Scripts/python scratch/2026-12-08_wing_defense/04_position_tilt.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm import prior_rapm  # noqa: E402
from openrapm.commands.console import one_thread, use_utf8  # noqa: E402
from openrapm.data.designs import DesignCache  # noqa: E402
from openrapm.settings import PRODUCT  # noqa: E402

use_utf8()
pd.set_option("display.width", 250)
GROUPS = ["guards the small", "guards the middle", "guards the big"]
HEIGHT_GROUPS = ["shortest third", "middle third", "tallest third"]
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))


def thirds(values: pd.Series, weights: pd.Series, names: list) -> pd.Series:
    order = values.sort_values(kind="stable").index
    share = weights.loc[order].cumsum() / weights.sum()
    return pd.Series(np.where(share <= 1 / 3, names[0], np.where(share <= 2 / 3, names[1], names[2])), index=order)


plain = pd.read_parquet(wd.OUT / "plain_rapm.parquet")
reg = pd.read_parquet(wd.OUT / "regulars.parquet")

print("== A and B, 2018-2026, groups by the height of the players guarded; players with 1,000 defensive possessions")
merged = reg.merge(plain[plain.penalty == 3000.0][["player_id", "season", "plain_def"]], on=["player_id", "season"]) \
            .merge(plain[plain.penalty == 13037.0][["player_id", "season", "plain_def"]]
                   .rename(columns={"plain_def": "plain_def_13037"}), on=["player_id", "season"])
rows = []
for name in GROUPS:
    g = merged[merged.group == name]
    w = g.poss_def
    rows.append({"group": name, "player-seasons": len(g),
                 "published defense": np.average(g.rating_def, weights=w),
                 "its prior": np.average(g.prior_def, weights=w), "its games' part": np.average(g.u_def, weights=w),
                 "plain RAPM, penalty 3,000": np.average(g.plain_def, weights=w),
                 "plain RAPM, penalty 13,037": np.average(g.plain_def_13037, weights=w)})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("top 30 of each season, counts by group (270 player-seasons):")
counts = {}
for column, label in (("rating_def", "published defense"), ("prior_def", "its prior"), ("u_def", "its games' part"),
                      ("plain_def", "plain RAPM, penalty 3,000")):
    counts[label] = merged.sort_values(column, ascending=False).groupby("season").head(30).group.value_counts() \
        .reindex(GROUPS)
print(pd.DataFrame(counts).to_string())

# plain RAPM averaged over a player's seasons, so one noisy season counts less
career = merged.groupby("player_id").apply(lambda g: pd.Series({
    "plain_def": np.average(g.plain_def, weights=g.poss_def), "rating_def": np.average(g.rating_def, weights=g.poss_def),
    "poss": g.poss_def.sum(), "group": g.group.mode().iloc[0], "name": g.player_name.iloc[-1]}), include_groups=False)
career = career[career.poss >= 5000]
print(f"\nplayers with 5,000 defensive possessions over 2018-2026 ({len(career)}): the top 40 by each, counts by group")
print(pd.DataFrame({"published defense": career.sort_values("rating_def", ascending=False).head(40).group.value_counts(),
                    "plain RAPM": career.sort_values("plain_def", ascending=False).head(40).group.value_counts()})
      .reindex(GROUPS).to_string())
print("the top 25 by plain RAPM averaged over 2018-2026:")
print(career.sort_values("plain_def", ascending=False).head(25)[["name", "group", "plain_def", "rating_def", "poss"]]
      .round(2).to_string(index=False))

# ------------------------------------------------------------------ C. the games' own level for each group
cfg = wd.config()
cache = DesignCache(cfg, keep=2)
target = PRODUCT.targets.defence
panel = wd.panel()
defence = panel[panel.side == "D"]
started, levels = time.time(), []
with one_thread():
    for season in range(1997, 2027):
        design = cache.season(season, target)
        rows = defence[defence.season == season].set_index("player_id")
        rows = rows[rows.possessions > 0]
        by_height = thirds(rows.height_in + 1e-6 * rows.weight_lb, rows.possessions, HEIGHT_GROUPS)
        flags = {"own height": by_height}
        if season >= 2018:
            guarded = pd.read_parquet(wd.OUT / "player_seasons.parquet")
            guarded = guarded[(guarded.season == season) & guarded.height_guarded.notna()].set_index("player_id")
            flags["height guarded"] = thirds(guarded.height_guarded, guarded.poss_def.fillna(0) + 1e-9, GROUPS)
        for kind, groups in flags.items():
            names = HEIGHT_GROUPS if kind == "own height" else GROUPS
            for low, high in ((names[0], names[1]), (names[2], names[1])):
                # one flag at a time against the middle group: +1 for the group, 0 for the middle, the third group
                # carried by a second run; a player outside both gets 0 and his own deviation
                flag = {player: 1.0 for player, group in groups.items() if group == low}
                fit = prior_rapm.fit(design, {}, flag, PRODUCT.ridge.penalty)
                levels.append(dict(season=season, kind=kind, group=low, against="everyone else",
                                   points_allowed_per_player=float(fit.prior_scale[1])))
        print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
levels = pd.DataFrame(levels)
levels.to_csv(wd.OUT / "group_levels.csv", index=False)
print("\n== C. Points allowed per 100 for each player of the group on the floor, against everyone else, set by the "
      "games alone (below 0: the group defends better)")
for kind in ("own height", "height guarded"):
    part = levels[levels.kind == kind]
    table = []
    for label, lo, hi in (("all seasons", 1997, 2026), *ERAS):
        era = part[(part.season >= lo) & (part.season <= hi)]
        for group, values in era.groupby("group", sort=False):
            v = values.points_allowed_per_player
            table.append(dict(seasons=label, group=group, mean=v.mean(), standard_error=v.std(ddof=1) / np.sqrt(len(v)),
                              seasons_below_zero=int((v < 0).sum()), n=len(v)))
    print(kind)
    print(pd.DataFrame(table).round(3).to_string(index=False))
