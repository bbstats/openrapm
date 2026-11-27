import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 40)
X = pd.read_parquet("A:/code/spmm/scratch/2026-11-25_closest_defender/movement/tables/shots_clean.parquet")
X["blocked"] = X.blocker.notna()
X["ao"] = X.and_one == 1
for nm, s in (("all", X), ("blocked", X[X.blocked]), ("and_one", X[X.ao])):
    print(nm, len(s), s.how.value_counts(normalize=True).round(3).to_dict(),
          "lag q", s.mv_lag.quantile([.05, .25, .5, .75, .95]).round(2).tolist(),
          "rim_dist - pbp", (s.rim_dist - s.shot_dist).quantile([.1, .5, .9]).round(1).tolist())
b = X[X.blocked]
print(b.groupby("how").apply(lambda s: pd.Series(dict(n=len(s), closest=(s.blocker == s.d1).mean(), d1=s.dist1.mean()))))
a = X[X.ao]
print(a.groupby(pd.cut(a.mv_lag, [-5, 0.5, 1.5, 4, 10])).apply(lambda s: pd.Series(dict(n=len(s), closest=(s.fouler == s.d1).mean(), d1=s.dist1.mean(), rim=s.rim_dist.mean(), pbp=s.shot_dist.mean()))))
T = pd.read_parquet("A:/code/spmm/scratch/2026-11-25_closest_defender/movement/tables/shots.parquet")
T = T[T.kind == "trip"]
print("trips", len(T), T.how.value_counts().to_dict())
print(T.groupby(pd.cut(T.mv_lag, [-5, 0.5, 1.5, 4, 10])).apply(lambda s: pd.Series(dict(n=len(s), closest=(s.fouler == s.d1).mean(), d1=s.dist1.mean(), rim=s.rim_dist.mean()))))
