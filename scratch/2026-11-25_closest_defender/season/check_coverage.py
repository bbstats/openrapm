"""Which quarter keys of a season have served counts short of the play-by-play's attempts.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/check_coverage.py 2015
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import BANDS, CACHE, shots  # noqa: E402

season = int(sys.argv[1])
s = shots(season)
dates = (CACHE / f"{season}_dates.txt").read_text(encoding="utf-8").split()
sv = pd.concat([pd.read_parquet(CACHE / f"counts_{season}" / f"{d}_shooter.parquet") for d in dates])
de = pd.concat([pd.read_parquet(CACHE / f"counts_{season}" / f"{d}_defender.parquet") for d in dates])
att = s[s.date.isin(dates)].groupby("qkey").size()
r = pd.DataFrame({"attempts": att, "defender_overall": de.groupby("qkey").overall.sum(),
                  "shooter_ranges": sv.groupby("qkey")[BANDS].sum().sum(1)}).fillna(0)
r["def_share"] = r.defender_overall / r.attempts
r["shot_share"] = r.shooter_ranges / r.attempts
print(r[(r.def_share < 0.99) | (r.shot_share < 0.99)].round(4).to_string())
print(f"overall: defender {r.defender_overall.sum() / r.attempts.sum():.5f}, shooter {r.shooter_ranges.sum() / r.attempts.sum():.5f}")
