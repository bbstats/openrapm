"""Small descriptive reads: the closest defender between the shooter and the rim, closing over the last second,
and how often a shooter's per-game band counts pin down a single shot's band."""
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 40)
X = pd.read_parquet("A:/code/spmm/scratch/2026-11-25_closest_defender/movement/tables/shots_clean.parquet")
SPOTS = ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]
X["between"] = X.cos1 > np.cos(np.radians(45))
X["close05"] = X.dist1_05 - X.dist1
X["close10"] = X.dist1_10 - X.dist1
X["lead"] = X.dist2 - X.dist1
rows = []
for sp in SPOTS + ["ALL"]:
    s = X if sp == "ALL" else X[X.spot == sp]
    rows.append(dict(spot=sp, n=len(s), between=s.between.mean(), between_guard=s[s.is_guard].between.mean(),
                     between_helper=s[~s.is_guard].between.mean(),
                     closing_ft_05s=s.close05.median(), closing_ft_10s=s.close10.median(),
                     closing_ft_05s_make=s[s.made == 1].close05.median(), closing_ft_05s_miss=s[s.made == 0].close05.median(),
                     second_within_1ft=(s.lead < 1).mean(), rim_dist_median=s.rim_dist.median()))
t = pd.DataFrame(rows).set_index("spot").round(3)
print(t.to_string())
t.to_csv("A:/code/spmm/scratch/2026-11-25_closest_defender/movement/tables/between_closing.csv")
n = X.groupby(["game_id", "shooter", "value"]).action_number.transform("size")
print("\nshare of attempts that are the shooter's only attempt of that value that game:",
      X.assign(n=n).groupby("value").n.apply(lambda s: round((s == 1).mean(), 3)).to_dict())
print("share with 1-3 attempts of that value:", X.assign(n=n).groupby("value").n.apply(lambda s: round((s <= 3).mean(), 3)).to_dict())
