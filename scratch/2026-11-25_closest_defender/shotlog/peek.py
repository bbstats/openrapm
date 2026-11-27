import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
R = "A:/code/spmm/data/raw/"
for p in ["bio/2015_RS.parquet", "dashboards/tracking/defend_overall/2015_RS.parquet",
          "dashboards/tracking/defend_less_than_6ft/2015_RS.parquet",
          "dashboards/tracking/defend_3_pointers/2015_RS.parquet",
          "dashboards/tracking/pt_defense/2015_RS.parquet", "box/2015/0021400001.parquet"]:
    d = pd.read_parquet(R + p)
    print(p, d.shape)
    print(d.head(2).T.to_string()[:2500])
    print()
j = pd.read_parquet("A:/code/spmm/scratch/2026-11-25_closest_defender/shared/shotlog_2015_joined.parquet")
print(j.shape)
print(j.head(3).T.to_string())
print(j.dtypes.to_string())
print(j.context.value_counts(), j.spot.value_counts())
