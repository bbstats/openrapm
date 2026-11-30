"""Read-only: check 4's tables from rate_2027.py's two tables (notes/DECISIONS.md, "Box Adj's weights by how much of the
season has been played: the design and its rule").

1. the reproduction: today's published 2027 rows (outputs/season_ratings_product.parquet, read only) against the same
   season rated here as shipped, every player and the regulars, 250 or more offensive possessions (the site's cut for
   the season in progress)
2. the top 20 by total rating as shipped and with the early columns, offense, defense, total and the movement
3. every player moved by more than 0.1 points per 100 in total, sorted by movement
4. the largest movers each way with the made twos per 100 that moved them (the in-progress panel's padded rate, the
   line's input before it is standardized)

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/table_2027.py
"""
import sys

import numpy as np
import pandas as pd

from openrapm.data.config import load_config, resolve
from openrapm.data.panel import in_progress_panel

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
SEASON = 2027
REGULAR = 250
cfg = load_config()
OUT = resolve(cfg, "outputs")
D = OUT / "direct" / "early"
COLUMNS = ["rating_off", "rating_def", "rating_total"]

published = pd.read_parquet(OUT / "season_ratings_product.parquet")
published = published[published.season == SEASON].set_index("player_id")
shipped = pd.read_parquet(D / f"rated_{SEASON}_shipped.parquet").set_index("player_id")
early = pd.read_parquet(D / f"rated_{SEASON}_early.parquet").set_index("player_id")

# ---------------------------------------------------------------- 1. the reproduction
both = published[COLUMNS + ["poss_off", "player_name"]].join(shipped[COLUMNS], rsuffix="_here", how="outer")
rows = []
for who, part in (("every player", both), (f"{REGULAR}+ offensive possessions", both[both.poss_off >= REGULAR])):
    row = dict(players=who, count=len(part), missing_here=int(part.rating_total_here.isna().sum()),
               missing_published=int(part.rating_total.isna().sum()))
    for c in COLUMNS:
        row[f"largest gap {c}"] = float(np.nanmax(np.abs(part[c] - part[f"{c}_here"])))
    rows.append(row)
print("1. Today's published 2027 against the same season rated here as shipped, points per 100")
print(pd.DataFrame(rows).to_string(index=False))

# ---------------------------------------------------------------- 2-4. before and after
table = shipped[["player_name", "poss_off"] + COLUMNS].join(early[COLUMNS], rsuffix="_early")
for c in COLUMNS:
    table[f"moved_{c.split('_')[1]}"] = table[f"{c}_early"] - table[c]
panel = in_progress_panel(cfg)
panel = panel[(panel.season == SEASON) & (panel.side == "O")].drop_duplicates("player_id").set_index("player_id")
table["twos_made_per100"] = panel.twos_made_per100_uncentred.reindex(table.index)
table["twos_missed_per100"] = panel.twos_missed_per100_uncentred.reindex(table.index)
weights = panel.possessions.reindex(table.index).fillna(0.0)
league = np.average(table.twos_made_per100.fillna(0.0), weights=weights)
table.to_csv(D / "table_2027.csv")

shown = ["player_name", "poss_off", "rating_off", "rating_def", "rating_total", "rating_off_early", "rating_def_early",
         "rating_total_early", "moved_total"]
before = table.sort_values("rating_total", ascending=False).head(20)
after = table.sort_values("rating_total_early", ascending=False).head(20)
print(f"\n2. The top 20 as shipped, sorted by total as shipped; points per 100, defense positive good")
print(before[shown].round(3).to_string(index=False))
print(f"\n   The top 20 with the early columns, sorted by total with them")
print(after[shown].round(3).to_string(index=False))
moved = table[table.moved_total.abs() > 0.1].sort_values("moved_total")
print(f"\n3. Every player moved by more than 0.1 in total: {len(moved)} of {len(table)}; "
      f"possession-weighted league twos made per 100 {league:.2f}")
print(moved[["player_name", "poss_off", "twos_made_per100", "twos_missed_per100", "moved_off", "moved_def",
             "moved_total", "rating_total", "rating_total_early"]].round(3).to_string(index=False))
print("\n4. Largest movers each way, 250+ offensive possessions")
big = table[table.poss_off >= REGULAR].sort_values("moved_total")
cols = ["player_name", "poss_off", "twos_made_per100", "twos_missed_per100", "moved_off", "moved_def", "moved_total"]
print("lowered\n" + big.head(10)[cols].round(3).to_string(index=False))
print("raised\n" + big.tail(10).iloc[::-1][cols].round(3).to_string(index=False))
spread = table[table.poss_off >= REGULAR]
print(f"\nspread among {len(spread)} players with {REGULAR}+ offensive possessions, offense as shipped "
      f"{spread.rating_off.std():.3f}, with the early columns {spread.rating_off_early.std():.3f}; movement in total: "
      f"median absolute {spread.moved_total.abs().median():.3f}, largest {spread.moved_total.abs().max():.3f}")
print(f"correlation of the movement on offense with made twos per 100, {REGULAR}+: "
      f"{spread.moved_off.corr(spread.twos_made_per100):+.3f}")
