"""Review: what the helper tables hold (columns only), and the C4 counts that need no fit."""
import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 80)
OUT = "outputs/wing_defense/"
ps = pd.read_parquet(OUT + "player_seasons.parquet")
reg = pd.read_parquet(OUT + "regulars.parquet")
z = pd.read_parquet(OUT + "z_2026.parquet")
plain = pd.read_parquet(OUT + "plain_rapm.parquet")
for name, frame in (("player_seasons", ps), ("regulars", reg), ("z_2026", z), ("plain_rapm", plain)):
    print(name, frame.shape, list(frame.columns))
print(z.head(3).T.to_string())
print("\nsteal columns, player-seasons with 500+ defensive possessions:")
part = ps[(ps.poss_def >= 500) & ps.top_share.notna()]
print(part[[c for c in part.columns if "steal" in c or c in ("top_share", "deflections_vs_league_avg")]].describe().round(3).to_string())

# ---------------------------------------------------------------- C4 from the saved tables
levels = pd.read_csv(OUT + "group_levels.csv")
print("\n== C4: points allowed per player of the group on the floor (the study's group_levels.csv)")
for (kind, group), g in levels.groupby(["kind", "group"]):
    v = g.set_index("season").points_allowed_per_player
    eras = "; ".join(f"{lo}-{hi} {v[(v.index >= lo) & (v.index <= hi)].mean():+.2f}" for lo, hi in ((1997, 2006), (2007, 2016), (2017, 2026)))
    print(f"{kind:15s} {group:18s} mean {v.mean():+.3f} se {v.std(ddof=1) / np.sqrt(len(v)):.3f} below0 {(v < 0).sum()}/{len(v)} | {eras} | last 5 {v.iloc[-5:].mean():+.2f}")
print("\n== C4: top 30 of each season 2018-2026 by group")
GROUPS = ["guards the small", "guards the middle", "guards the big"]
for penalty in (3000.0, 13037.0):
    m = reg.merge(plain[plain.penalty == penalty][["player_id", "season", "plain_def", "plain_off"]], on=["player_id", "season"])
    pool = m.group.value_counts().reindex(GROUPS)
    top = m.sort_values("plain_def", ascending=False).groupby("season").head(30)
    counts = top.group.value_counts().reindex(GROUPS)
    by_season = top[top.group == "guards the big"].groupby("season").size()
    chance = 270 * pool / pool.sum()
    print(f"penalty {penalty:,.0f}: pool {pool.to_dict()} | top-30 counts {counts.to_dict()} | by chance from the pool {chance.round(1).to_dict()} "
          f"| the big by season {by_season.to_dict()}")
    if penalty == 3000.0:
        pub = m.sort_values("rating_def", ascending=False).groupby("season").head(30).group.value_counts().reindex(GROUPS)
        print("   published rating top-30 counts:", pub.to_dict())
        # is the plain defense tilt a net tilt? the same top 30 by plain offense and by plain total
        off = m.sort_values("plain_off", ascending=False).groupby("season").head(30).group.value_counts().reindex(GROUPS)
        m["plain_total"] = m.plain_off + m.plain_def
        tot = m.sort_values("plain_total", ascending=False).groupby("season").head(30).group.value_counts().reindex(GROUPS)
        print("   plain offense top-30 counts:", off.to_dict(), "| plain offense+defense top-30 counts:", tot.to_dict())
        print("   group means, possession-weighted: " + "; ".join(
            f"{g}: def {np.average(m[m.group == g].plain_def, weights=m[m.group == g].poss_def):+.2f} off "
            f"{np.average(m[m.group == g].plain_off, weights=m[m.group == g].poss_def):+.2f}" for g in GROUPS))
        # the possessions of the top 30: is the list full of low-minute players at penalty 3,000?
        print("   median defensive possessions: top 30 by plain", int(top.poss_def.median()), "| all regulars", int(m.poss_def.median()))
