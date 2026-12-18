"""Read-only: the grid screen's change in the within-season test's error against x, all 30 seasons and the three eras on
one chart.  Each line is named at its left end, where the four sit apart (at x = 1 all 30 and 2017-2026 meet), and
wears a white edge so a crossing stays readable; all 30 is drawn last, on top.

    .venv/Scripts/python scratch/2026-12-18_usage/grid_chart.py [ENDS]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, SECONDARY, RULE, GRID = "#191919", "#666666", "#cccccc", "#eeeeee"
LINES = [("1997-2006", "#257de0", 2.0), ("2007-2016", "#f47230", 2.0), ("2017-2026", "#00b894", 2.0),
         ("all 30", INK, 2.6)]
ends = sys.argv[1] if len(sys.argv) > 1 else "both"
table = pd.read_csv("outputs/direct/usage_screen_grid/screen.csv")
part = table[(table.ends == ends) & table.candidate.str.startswith("usage_")].copy()
part["x"] = part.candidate.str[-3:].astype(int) / 100

fig, ax = plt.subplots(figsize=(8.5, 5), dpi=200)
ax.axhline(0, color="#999999", linewidth=1)
for era, color, width in LINES:
    rows = part[part.era == era].sort_values("x")
    ax.plot(rows.x, rows.change, color=color, linewidth=width, solid_capstyle="round",
            path_effects=[effects.Stroke(linewidth=width + 3, foreground="white"), effects.Normal()])
    ax.annotate(era, (rows.x.iloc[0], rows.change.iloc[0]), xytext=(-8, 0), textcoords="offset points",
                ha="right", va="center", fontsize=9.5, color=INK)
ax.set_xlim(-0.2, 1.02)
ax.set_xticks(np.arange(0, 1.01, 0.1))
ax.set_xlabel("Passer's share of an assisted make, x", color=INK)
ax.set_ylabel("Change in within-season error", color=SECONDARY)
ax.grid(axis="y", color=GRID)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(RULE)
ax.spines["bottom"].set_bounds(0, 1)
ax.tick_params(colors=SECONDARY)
fig.tight_layout()
out = f"outputs/direct/usage_screen_grid/grid_{ends}.png"
fig.savefig(out)
print(out)
