"""Read-only: the grid screen's change in the within-season test's error against x, one panel each for all 30 seasons
and the three eras, a shared y-axis, the best x of each panel marked with its value.

    .venv/Scripts/python scratch/2026-12-18_usage/grid_chart.py [ENDS]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, SECONDARY, RULE, GRID, LINE = "#191919", "#666666", "#cccccc", "#eeeeee", "#257de0"
ends = sys.argv[1] if len(sys.argv) > 1 else "both"
table = pd.read_csv("outputs/direct/usage_screen_grid/screen.csv")
part = table[(table.ends == ends) & table.candidate.str.startswith("usage_")].copy()
part["x"] = part.candidate.str[-3:].astype(int) / 100
eras = ["all 30", "1997-2006", "2007-2016", "2017-2026"]
low = part.change.min()

fig, axes = plt.subplots(2, 2, figsize=(9, 6), dpi=200, sharex=True, sharey=True)
for ax, era in zip(axes.ravel(), eras):
    rows = part[part.era == era].sort_values("x")
    ax.axhline(0, color="#999999", linewidth=1)
    ax.plot(rows.x, rows.change, color=LINE, linewidth=2)
    best = rows.loc[rows.change.idxmin()]
    ax.plot([best.x], [best.change], "o", color=LINE, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate(f"{best.change:+.4f}", (best.x, best.change), xytext=(0, -14), textcoords="offset points",
                ha="center" if 0.1 < best.x < 0.9 else ("left" if best.x <= 0.1 else "right"), fontsize=9,
                color=INK)
    ax.text(0.02, 0.06, era, transform=ax.transAxes, fontsize=10, color=INK, va="bottom")
    ax.set_ylim(low * 1.3, 0.004)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.grid(axis="y", color=GRID)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=SECONDARY, labelsize=9)
fig.supxlabel("Passer's share of an assisted make, x", color=INK, fontsize=10)
fig.supylabel("Change in within-season error", color=SECONDARY, fontsize=10)
fig.tight_layout()
out = f"outputs/direct/usage_screen_grid/grid_{ends}.png"
fig.savefig(out)
print(out)
