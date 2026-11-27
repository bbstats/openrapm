"""A first look at the two complete shot logs: columns, coverage, the tracking fields' ranges, and candidate dates.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f0_look.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm.data.config import load_config
from openrapm.data.ingest import load_gamelog

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "shared"
pd.set_option("display.width", 250)

for season in (2014, 2015):
    j = pd.read_parquet(SHARED / f"shotlog_{season}_full_joined.parquet")
    print(season, j.shape)
    print(j.dtypes.to_string())
    print(j[["shot_clock", "dribbles", "touch_time", "log_dist", "def_dist", "shot_dist"]].describe().round(2))
    print("shot clock missing", j.shot_clock.isna().mean().round(4), "touch<0", (j.touch_time < 0).mean().round(4),
          "touch==0", (j.touch_time == 0).mean().round(4))
    gl = load_gamelog(season, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    j = j.merge(gl, left_on="game_id", right_on="GAME_ID", how="left")
    print("no date", j.GAME_DATE.isna().sum())
    if season == 2015:
        floor = pd.read_parquet(SHARED / "floor_2015_RS.parquet", columns=["game_id", "action_type"])
        fga = floor[floor.action_type.isin(["Made Shot", "Missed Shot"])].groupby("game_id").size().rename("fga")
        per = j.groupby("game_id").size().rename("logged").to_frame().join(fga, how="right").fillna(0)
        per = per.join(gl.set_index("GAME_ID"))
        d = per.groupby("GAME_DATE").agg(games=("fga", "size"), fga=("fga", "sum"), logged=("logged", "sum"))
        d["share"] = d.logged / d.fga
        d = d[d.games >= 9].sort_values("share", ascending=False)
        print(d.head(25).to_string())
