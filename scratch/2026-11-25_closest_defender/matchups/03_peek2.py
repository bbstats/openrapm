"""Box score columns and how the floor table writes blocks, fouls and free throws."""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_colwidth", 70)
R = Path("A:/code/spmm/data/raw")
S = Path("A:/code/spmm/scratch/2026-11-25_closest_defender/shared")
b = pd.read_parquet(R / "box/2027/0022600001.parquet")
print(b.dtypes)
print(b.head(2).T)
f = pd.read_parquet(S / "floor_2027_RS.parquet")
g = f[f.game_id == "0022600001"]
cols = ["action_number", "action_id", "period", "clock_s", "team_id", "person_id", "action_type", "sub_type",
        "description", "shot_value"]
print(g[cols].iloc[0:80].to_string())
print(f[f.action_type == "Foul"].sub_type.value_counts())
print(f[f.action_type == "Free Throw"].sub_type.value_counts())
print(f[f.action_type == ""].description.str.extract(r"(BLOCK|STEAL)")[0].value_counts())
