"""Look at the inputs before writing the read: columns, row counts, and that the dribble and touch rows line up."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent.parent
TAGS = {2014: "2014_163d", 2015: "2015_162d", 2016: "2016_161d", 2017: "2017_162d", 2019: "2019_168d",
        2024: "2024_160d", 2025: "2025_163d", 2026: "2026_164d"}

for season, tag in TAGS.items():
    per = pd.read_parquet(BASE / "season" / "out" / f"{tag}_per_shot.parquet")
    n = tag.split("_")[1][:-1]
    dq = pd.read_parquet(BASE / "season" / "cache" / f"{tag}_f{n}_dribble_Q.parquet")
    tq = pd.read_parquet(BASE / "season" / "cache" / f"{tag}_f{n}_touch_Q.parquet")
    pl = pd.read_parquet(BASE / "season" / "cache" / f"{tag}_em_Q_placebo_dates.parquet")
    if season == 2014:
        print(per.columns.tolist())
        print(per.head(3).T)
        print(dq.head(3), tq.head(3), pl.head(3))
    four = per[["free_b0_2", "free_b2_4", "free_b4_6", "free_b6p"]].sum(1)
    print(season, len(per), len(dq), len(tq), len(pl), "has_counts", per.has_counts.mean().round(4),
          "four sum==0", (four < 1e-9).mean().round(5), "mean none", per.free_none.mean().round(4),
          "dates", per.date.nunique(), "games", per.game_id.nunique(), flush=True)
