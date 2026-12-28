"""2026's big men by name with their published defense rating: in the top third by height guarded in most held-back sets."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import read156 as r
from read156 import lean, p4, rv
lean.fold_file, rv.FILE_COLUMNS = r.L.fold_file_of(r.BUILD), r.TRAITS
sets = [pd.Series(p4.perimeter_z(t, poss)[:, 7], index=ids) for ids, poss, t in rv.raw_tables(2026)]
big = pd.concat(sets, axis=1).fillna(0).mean(axis=1)
pub = pd.read_parquet(r.ROOT / "outputs" / "season_ratings_product.parquet")
new = pd.read_parquet(r.ROOT / "outputs" / f"season_ratings_{r.BUILD}_halfway_step4.parquet")
p, n = (d[d.season == 2026].set_index("player_id") for d in (pub, new))
both = p.index.intersection(n.index)
print("published less poly152's shipped stage, 2026, largest gap on defense:", round(float((p.rating_def - n.rating_def).loc[both].abs().max()), 3))
p = p.assign(big=big.reindex(p.index)).query("poss_def >= 1000")
p["def_rank"] = p.rating_def.rank(ascending=False).astype(int)
bigs = p[p.big > 0.5].sort_values("rating_def", ascending=False)
print(len(p), "players of 1,000 possessions or more,", len(bigs), "of them big men; big men in the defense top 20:", int((bigs.def_rank <= 20).sum()))
print("average defense rating, by possessions: big men", round(np.average(bigs.rating_def, weights=bigs.poss_def), 2), "others",
      round(np.average(p[p.big <= 0.5].rating_def, weights=p[p.big <= 0.5].poss_def), 2))
print(bigs[["player_name", "rating_off", "rating_def", "rating_total", "def_rank", "poss_def"]].head(12).round(2).to_string(index=False))
# the reads stop before the swap step; what that step does to the big men, every season, tallest third by listed height
panel = pd.read_parquet(r.ROOT / "outputs" / "season_panel.parquet", columns=["player_id", "season", "height_in"]).drop_duplicates(["player_id", "season"])
j = pub.merge(new[["player_id", "season", "rating_def"]], on=["player_id", "season"], suffixes=("", "_before")).merge(panel, on=["player_id", "season"])
rows = []
for season, g in j[(j.season <= 2026) & (j.poss_def > 0)].groupby("season"):
    flag = r.third(g.height_in.to_numpy(float), g.poss_off.to_numpy(float)) == 1
    gap = [np.average(g[c][flag], weights=g.poss_def[flag]) - np.average(g[c][~flag], weights=g.poss_def[~flag]) for c in ("rating_def_before", "rating_def")]
    rows.append((season, *gap))
t = pd.DataFrame(rows, columns=["season", "before", "after"]).set_index("season")
print("gap in average defense rating, big men less everyone else, before and after the swap step:", t.mean().round(3).to_dict(), "2018-2026", t.loc[2018:].mean().round(3).to_dict())
