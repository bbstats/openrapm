"""Read-only: the grid screen's change in the within-season test's error against x, all 30 seasons and each era.

    .venv/Scripts/python scratch/2026-12-18_usage/grid_chart.py [ENDS]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ends = sys.argv[1] if len(sys.argv) > 1 else "both"
table = pd.read_csv("outputs/direct/usage_screen_grid/screen.csv")
part = table[(table.ends == ends) & table.candidate.str.startswith("usage_")].copy()
part["x"] = part.candidate.str[-3:].astype(int) / 100
lines = [("all 30", "#191919", 2.5, 7), ("1997-2006", "#257de0", 2.0, 0), ("2007-2016", "#f47230", 2.0, 0),
         ("2017-2026", "#00b894", 2.0, -7)]          # the last number nudges an end label that would touch another
fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
ax.axhline(0, color="#999999", linewidth=1)
for era, color, width, nudge in lines:
    rows = part[part.era == era].sort_values("x")
    ax.plot(rows.x, rows.change, color=color, linewidth=width, marker="o", markersize=3.5)
    ax.annotate(era, (rows.x.iloc[-1], rows.change.iloc[-1]), xytext=(8, nudge), textcoords="offset points",
                va="center", fontsize=9, color="#191919")
ax.set_xlabel("Passer's share of an assisted make, x", color="#191919")
ax.set_ylabel("Change in within-season error", color="#666666")
ax.set_xlim(-0.02, 1.18)
ax.set_xticks(np.arange(0, 1.01, 0.1))
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color("#cccccc")
ax.spines["bottom"].set_color("#cccccc")
ax.tick_params(colors="#666666")
ax.grid(axis="y", color="#eeeeee")
fig.tight_layout()
out = f"outputs/direct/usage_screen_grid/grid_{ends}.png"
fig.savefig(out)
print(out)
