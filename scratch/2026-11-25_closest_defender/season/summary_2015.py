"""Print the stage 2 headline tables from the saved CSVs.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/summary_2015.py
"""
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)
r = pd.read_csv(OUT / "2015_162d_range_scores.csv")
keep = ["all", "rim", "paint", "mid", "long_two", "corner_three", "above_break_three", "October to December",
        "January to April", "games with overtime", "forced outright", "not forced"]
r = r[r.subset.isin(keep)]
for c in ["top1", "top1_se", "chance", "log_loss"]:
    print(c)
    print(r.pivot_table(index="subset", columns="method", values=c, sort=False).reindex(keep).round(4).to_string())
d = pd.read_csv(OUT / "2015_162d_defender_scores.csv")
for c in ["top1", "top1_se", "chance", "log_loss", "shots"]:
    print(c)
    print(d.pivot_table(index="subset", columns="method", values=c, sort=False).round(4).to_string())
m = pd.read_csv(OUT / "2015_162d_make_logged_subsets.csv")
print(m.pivot_table(index="subset", columns="inputs", values="gain_se_by_game", sort=False).round(5).to_string())
print(m.groupby("subset", sort=False).shots.first().to_string())
