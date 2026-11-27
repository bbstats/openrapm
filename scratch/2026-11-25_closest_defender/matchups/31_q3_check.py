"""Check the season-level identity of 'closest defender' and 'charged' counts: 2027 season files, per-date sums
against them, the share of defender-seasons where the two are equal, and the 2025 -> 2026 repeat of the gap."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT, R  # noqa: E402

pd.set_option("display.width", 250)
for s in range(2018, 2028):
    ms = pd.read_parquet(R / f"dashboards/matchups/season/{s}_RS.parquet")
    ch = ms.groupby("DEF_PLAYER_ID").MATCHUP_FGA.sum()
    o = pd.read_parquet(R / f"dashboards/tracking/defend_overall/{s}_RS.parquet"); print(s, "dup", o.CLOSE_DEF_PERSON_ID.duplicated().sum()); o = o.drop_duplicates("CLOSE_DEF_PERSON_ID").set_index("CLOSE_DEF_PERSON_ID")
    j = pd.concat([ch.rename("ch"), o.D_FGA.rename("cl")], axis=1).dropna()
    j = j[j.ch >= 100]
    eq = (j.ch == j.cl).mean()
    within2 = ((j.ch - j.cl).abs() <= 0.02 * j.ch).mean()
    print(f"{s}: players {len(j)}, equal {eq:.3f}, within 2% {within2:.3f}, sum ratio {j.cl.sum() / j.ch.sum():.4f},"
          f" sd of ratio {(j.cl / j.ch).std():.4f}")
d = pd.read_csv(OUT / "q3_defender_seasons.csv")
d = d[d.ch_fga >= 300]
d["ratio"] = d.cl_fga / d.ch_fga
a = d[d.season == 2025][["pid", "ratio", "height"]]
b = d[d.season == 2026][["pid", "ratio"]]
y = a.merge(b, on="pid", suffixes=("_25", "_26"))
print("2025 -> 2026 repeat of closest/charged: r", round(y.ratio_25.corr(y.ratio_26), 3), "n", len(y))
print("2025 ratio vs height r", round(a.ratio.corr(a.height), 3))
# 2027 game-level: does the per-date sum of the 13 dates differ in the same direction as 2027 season?
g = pd.read_csv(OUT / "q3_defender_games.csv")
gg = g.groupby("pid").agg(ch=("ch_fga", "sum"), cl=("cl_fga", "sum"), h=("height", "first"))
gg = gg[gg.ch >= 40]
gg["ratio"] = gg.cl / gg.ch
print("2027, 13 dates, players with 40+ charged:", len(gg), "ratio sd", round(gg.ratio.std(), 3),
      "r with height", round(gg.ratio.corr(gg.h), 3))
ms = pd.read_parquet(R / "dashboards/matchups/season/2027_RS.parquet")
ch = ms.groupby("DEF_PLAYER_ID").MATCHUP_FGA.sum()
o = pd.read_parquet(R / "dashboards/tracking/defend_overall/2027_RS.parquet").set_index("CLOSE_DEF_PERSON_ID")
j = pd.concat([ch.rename("ch_season"), o.D_FGA.rename("cl_season")], axis=1).dropna()
j = j.join(gg, how="inner")
j["r_season"] = j.cl_season / j.ch_season
print("2027 per-player ratio, 13 dates vs whole season so far: r", round(j.ratio.corr(j.r_season), 3), "n", len(j))
