"""The isolation thread of the wing-defense claim, from the league's play-type tables on disk
(data/raw/dashboards/synergy, one row per player, season, phase and play type):

  1. the isolation share of plays, regular season against playoffs, every season on disk;
  2. the turnover rate of each play type (does a defender of isolations see fewer turnovers?);
  3. who defends isolations: isolation plays defended per 100 defensive possessions against the top-creator share,
     by position group, 2018-2026;
  4. whether points allowed per isolation repeats from one season to the next.

Description only; no rating is scored.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/13_isolation.py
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
pd.set_option("display.max_rows", 200)
ROOT = wd.ROOT / "data/raw/dashboards/synergy"
TYPES = ("isolation", "transition", "prballhandler", "prrollman", "postup", "spotup", "handoff", "cut", "offscreen",
         "offrebound", "misc")


def read(grouping: str, kind: str, season: int, phase: str) -> pd.DataFrame | None:
    path = ROOT / f"{grouping}_{kind}" / f"{season}_{phase}.parquet"
    if not path.exists():
        return None
    table = pd.read_parquet(path)
    return table if len(table) and "POSS" in table.columns else None


# ------------------------------------------------------------------ 1 and 2: shares and turnover rates by play type
rows = []
for season in range(1997, 2027):
    for phase in ("RS", "PO"):
        parts = {kind: read("offensive", kind, season, phase) for kind in TYPES}
        if any(part is None for part in parts.values()):
            continue
        total = sum(part.POSS.sum() for part in parts.values())
        for kind, part in parts.items():
            rows.append(dict(season=season, phase=phase, kind=kind, plays=part.POSS.sum(), share=part.POSS.sum() / total,
                             points_per_play=part.PTS.sum() / part.POSS.sum(),
                             turnover_rate=(part.TOV_POSS_PCT * part.POSS).sum() / part.POSS.sum()))
kinds = pd.DataFrame(rows)
print(f"seasons with every play type on disk: {sorted(kinds.season.unique())}")
iso = kinds[kinds.kind == "isolation"].pivot(index="season", columns="phase", values="share")
iso["difference"] = iso.PO - iso.RS
print("\n== 1. Isolation share of plays, by season")
print(iso.round(4).to_string())
d = iso.difference.dropna()
print(f"playoffs minus regular season: mean {d.mean():+.4f}, standard error {d.std(ddof=1) / np.sqrt(len(d)):.4f}, "
      f"above 0 in {int((d > 0).sum())} of {len(d)} seasons; regular season mean {iso.RS.mean():.4f}, playoffs "
      f"{iso.PO.mean():.4f}")
print("\n== 2. By play type, regular seasons pooled: share of plays, points per play, turnover rate")
regular = kinds[kinds.phase == "RS"]
by = regular.groupby("kind").apply(lambda g: pd.Series({
    "share": g.plays.sum() / regular.plays.sum(),
    "points_per_play": (g.points_per_play * g.plays).sum() / g.plays.sum(),
    "turnover_rate": (g.turnover_rate * g.plays).sum() / g.plays.sum()}), include_groups=False)
print(by.sort_values("share", ascending=False).round(4).to_string())
print("playoffs:")
post = kinds[kinds.phase == "PO"]
by = post.groupby("kind").apply(lambda g: pd.Series({
    "share": g.plays.sum() / post.plays.sum(),
    "points_per_play": (g.points_per_play * g.plays).sum() / g.plays.sum(),
    "turnover_rate": (g.turnover_rate * g.plays).sum() / g.plays.sum()}), include_groups=False)
print(by.sort_values("share", ascending=False).round(4).to_string())

# ------------------------------------------------------------------ 3. who defends isolations
players = pd.read_parquet(wd.OUT / "player_seasons.parquet")
groups = pd.read_parquet(wd.OUT / "regulars.parquet")[["season", "player_id", "group"]]
frames = []
for season in range(2018, 2027):
    table = read("defensive", "isolation", season, "RS")
    if table is None:
        continue
    table = table.groupby("PLAYER_ID").agg(iso_plays=("POSS", "sum"), iso_points=("PTS", "sum")).reset_index()
    frames.append(table.rename(columns={"PLAYER_ID": "player_id"}).assign(season=season))
defended = pd.concat(frames, ignore_index=True)
reg = players.merge(groups, on=["season", "player_id"]).merge(defended, on=["season", "player_id"], how="left")
reg["iso_plays"] = reg.iso_plays.fillna(0.0)
reg["iso_per100"] = 100.0 * reg.iso_plays / reg.poss_def
reg["iso_points_per_play"] = reg.iso_points / reg.iso_plays.where(reg.iso_plays > 0)
print("\n== 3. Isolation plays defended per 100 defensive possessions, regulars 2018-2026")
print(reg.groupby("group").apply(lambda g: pd.Series({
    "player_seasons": len(g), "iso_defended_per100": np.average(g.iso_per100, weights=g.poss_def),
    "points_per_iso": g.iso_points.sum() / g.iso_plays.sum(),
    "corr_with_top_creator_share": wd.weighted_corr(g.iso_per100 - g.groupby("season").iso_per100.transform("mean"),
                                                    g.top_share - g.groupby("season").top_share.transform("mean"),
                                                    g.poss_def.to_numpy(float))}), include_groups=False)
      .round(3).to_string())
perimeter = reg[reg.group.isin(["guards the small", "guards the middle"])].copy()
perimeter["fifth"] = perimeter.groupby("season").top_share.transform(
    lambda c: pd.qcut(c.rank(method="first"), 5, labels=False)) + 1
print("perimeter defenders by fifth of the top-creator share (5 is the stoppers):")
print(perimeter.groupby("fifth").apply(lambda g: pd.Series({
    "top_creator_share": np.average(g.top_share, weights=g.poss_def),
    "iso_defended_per100": np.average(g.iso_per100, weights=g.poss_def),
    "points_per_iso": g.iso_points.sum() / g.iso_plays.sum(),
    "steals_per100": np.average(g.steals_per100, weights=g.poss_def),
    "rating_def": np.average(g.rating_def, weights=g.poss_def), "n": len(g)}), include_groups=False)
      .round(3).to_string())
print("the 15 regulars who defended the most isolations per 100, 2026:")
last = reg[reg.season == 2026].sort_values("iso_per100", ascending=False).head(15)
print(last[["player_name", "group", "iso_plays", "iso_per100", "iso_points_per_play", "top_share", "rating_def"]]
      .round(3).to_string(index=False))
print("the 12 largest top-creator shares of 2026 and the isolations they defended:")
last = reg[(reg.season == 2026) & (reg.poss_def >= 1500)].sort_values("top_share", ascending=False).head(12)
print(last[["player_name", "group", "top_share", "iso_plays", "iso_per100", "iso_points_per_play", "steals_per100",
            "rating_def"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ 4. does points allowed per isolation repeat?
print("\n== 4. Points allowed per isolation, one season against the next, players with enough isolations in both")
pairs = reg.merge(reg.assign(season=reg.season - 1), on=["player_id", "season"], suffixes=("", "_next"))
for least in (30, 50, 80):
    both = pairs[(pairs.iso_plays >= least) & (pairs.iso_plays_next >= least)]
    w = np.minimum(both.iso_plays, both.iso_plays_next).to_numpy(float)
    print(f"  {least}+ isolations in both seasons: {len(both)} pairs, correlation "
          f"{wd.weighted_corr(both.iso_points_per_play, both.iso_points_per_play_next, w):+.3f}; isolations defended "
          f"per 100 repeats at {wd.weighted_corr(both.iso_per100, both.iso_per100_next, w):+.3f}; the top-creator "
          f"share at {wd.weighted_corr(both.top_share, both.top_share_next, w):+.3f}")
