"""Look at the shapes of the files this slice reads."""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
R = Path("A:/code/spmm/data/raw")
S = Path("A:/code/spmm/scratch/2026-11-25_closest_defender/shared")

m = pd.read_parquet(R / "dashboards/matchups/games/2027/0022600001.parquet")
print(m.dtypes)
print(m.head(5).T)
h = pd.read_parquet(R / "dashboards/hustle/games/2027/0022600001.parquet")
print(h.dtypes)
print(h.head(3).T)
ms = pd.read_parquet(R / "dashboards/matchups/season/2024_RS.parquet")
print(ms.dtypes)
print(len(ms))
ms97 = pd.read_parquet(R / "dashboards/matchups/season/1997_RS.parquet")
print("1997 rows", len(ms97))
d = pd.read_parquet(R / "dashboards/tracking/defend_overall/2024_RS.parquet")
print(d.dtypes)
print(d.head(3).T)
for k in ["defend_2_pointers", "defend_3_pointers", "defend_less_than_6ft"]:
    x = pd.read_parquet(R / f"dashboards/tracking/{k}/2024_RS.parquet")
    print(k, list(x.columns))
hp = pd.read_parquet(R / "dashboards/hustle/players/2024_RS.parquet")
print(list(hp.columns))
f = pd.read_parquet(S / "floor_2027_RS.parquet")
print(f.dtypes)
print(len(f), f.game_id.nunique())
print(f.action_type.value_counts())
p = pd.read_parquet(R / "pbp/2027/0022600001.parquet")
print(p.dtypes)
print(list((R / "box").iterdir())[:5])
print(list((R / "bio").iterdir())[:5])
print(list((R / "gamelog").iterdir())[-5:])
