import numpy as np, pandas as pd
pd.set_option("display.width", 250)
OUT = "outputs/wing_defense/"
lv = pd.read_csv(OUT + "review/p05_levels_1997_2026.csv")
for (target, group), g in lv.groupby(["target", "group"]):
    v = g.set_index("season").points_allowed_per_player
    eras = "; ".join(f"{lo}-{hi} {v[(v.index >= lo) & (v.index <= hi)].mean():+.2f}" for lo, hi in ((1997, 2006), (2007, 2016), (2017, 2026)))
    print(f"{target:11s} {group:15s} mean {v.mean():+.3f} se {v.std(ddof=1)/np.sqrt(len(v)):.3f} below0 {(v<0).sum()}/{len(v)} | {eras}")
raw = pd.read_parquet(OUT + "review/p05_plain_raw_1997_2026.parquet")
reg = pd.read_parquet(OUT + "regulars.parquet")
plain = pd.read_parquet(OUT + "plain_rapm.parquet")
GROUPS = ["guards the small", "guards the middle", "guards the big"]
for penalty in (3000.0, 13037.0):
    m = reg.merge(raw[raw.penalty == penalty][["player_id", "season", "raw_def"]], on=["player_id", "season"]) \
           .merge(plain[plain.penalty == penalty][["player_id", "season", "plain_def"]], on=["player_id", "season"])
    for column in ("plain_def", "raw_def"):
        top = m.sort_values(column, ascending=False).groupby("season").head(30)
        print(f"penalty {penalty:,.0f} {column}: top-30 counts {top.group.value_counts().reindex(GROUPS).to_dict()} | the big by season "
              f"{top[top.group == 'guards the big'].groupby('season').size().to_dict()} | group means "
              + "; ".join(f"{g} {np.average(m[m.group == g][column], weights=m[m.group == g].poss_def):+.2f}" for g in GROUPS))
    print("   correlation of raw-points and shipped-target plain defense among regulars:", round(m.raw_def.corr(m.plain_def), 3))
