"""Columns of the pulled files, the bio table, and the season matchup help columns."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import DL, R, bio  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
for p in [DL / "defend_date/2026-11-02__Overall.parquet", DL / "defend_date/2026-11-02__Less_Than_6Ft.parquet",
          DL / "shot_date/2026-11-02__0_2_Feet___Very_Tight.parquet",
          DL / "shot_season/2019__2_4_Feet___Tight.parquet"]:
    x = pd.read_parquet(p)
    print(p.name, len(x))
    print(x.head(2).T)
bi = bio()
print(bi.columns.tolist())
print(bi.head(3).T)
for s in range(2018, 2027):
    ms = pd.read_parquet(R / f"dashboards/matchups/season/{s}_RS.parquet")
    print(s, len(ms), "HELP_FGA sum", ms.HELP_FGA.sum(), "HELP_BLK", ms.HELP_BLK.sum(), "MATCHUP_FGA",
          ms.MATCHUP_FGA.sum(), "BLK", ms.MATCHUP_BLK.sum(), "SFL", ms.SFL.sum())
