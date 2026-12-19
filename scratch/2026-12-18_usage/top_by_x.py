"""Read-only: one season's usage with four average teammates at several x, the passer's share of an assisted make.

    .venv/Scripts/python scratch/2026-12-18_usage/top_by_x.py SEASON X [X ...]
"""
import sys

import pandas as pd

from openrapm import usage
from openrapm.data import usage_files

sys.stdout.reconfigure(encoding="utf-8")
season, xs = int(sys.argv[1]), [float(x) for x in sys.argv[2:]]
stints = pd.read_parquet(f"data/stints/{season}_RS.parquet")
teams = usage_files.player_teams(season).set_index("player_id")
table = teams[["firstName", "familyName"]].copy()
for x in xs:
    lineup, used = usage.credit_counts(stints, x)
    fit = usage.fit(lineup, used).set_index("player_id")
    table[f"raw x={x:g}"] = fit["raw_share"]
    table[f"usage x={x:g}"] = usage.usage_with_average(fit["score"], fit["plays_on_floor"])
    table["plays_on_floor"] = fit["plays_on_floor"]
table = table[table["plays_on_floor"] >= 1500].dropna()
table["player"] = table["firstName"] + " " + table["familyName"]
last = f"usage x={xs[-1]:g}"
show = ["player", *[c for c in table.columns if c.startswith(("raw", "usage"))]]
pd.set_option("display.width", 250)
print(table.sort_values(last, ascending=False)[show].head(20).to_string(index=False, float_format=lambda v: f"{v:.1%}"))
