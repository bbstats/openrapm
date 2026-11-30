"""Read-only: 2026-27 as published, with the two-point pair, and with ext2_read.py's final set, side by side.

Pieces are each early column's part of a player's rating before team totals are held, in points per 100, defense in
the published sign: the line-input columns from the inputs the build read (inputs_2027.parquet), the tier and gap
columns from rate_2027.py's extras_2027_ext2.parquet.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/ext2_table.py
"""
import json
import sys

import pandas as pd

from openrapm.data.config import load_config, resolve
from openrapm.data.seasons import share_played

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 30)
cfg = load_config()
OUT = resolve(cfg, "outputs")
D = OUT / "direct" / "early"
g = max(0.0, 1.0 - share_played(2027, cfg) / 0.75)
found = json.loads((D / "weights_ext2_2027.json").read_text())
published = pd.read_parquet(OUT / "season_ratings_product.parquet")
published = published[published.season == 2027].set_index("player_id")
pair = pd.read_parquet(D / "rated_2027_pair.parquet").set_index("player_id")
final = pd.read_parquet(D / "rated_2027_ext2.parquet").set_index("player_id")
inputs = pd.read_parquet(D / "inputs_2027.parquet")
inputs = {side: part.drop(columns="side").set_index("player_id") for side, part in inputs.groupby("side")}
extras = pd.read_parquet(D / "extras_2027_ext2.parquet")
scale = {"O": float(published.prior_scale_off.iloc[0]), "D": -float(published.prior_scale_def.iloc[0])}

table = published[["player_name", "poss_off", "rating_off", "rating_def", "rating_total"]].copy()
table["pair total"] = pair.rating_total.reindex(table.index)
table["pair moved"] = table["pair total"] - table.rating_total
table["final total"] = final.rating_total.reindex(table.index)
table["final moved"] = table["final total"] - table.rating_total
pieces = []
for side, part in found["additions"].items():
    for name, w in part.items():
        label = f"{side} {name}"
        table[label] = (g * w * scale[side] * inputs[side][name]).reindex(table.index)
        pieces.append(label)
for name, part in extras.groupby("column"):
    side = name[0]
    table[name] = (part.set_index("player_id").piece * scale[side]).reindex(table.index)
    pieces.append(name)
table.to_csv(D / "ext2_table_2027.csv")
print(f"fade {g:.4f}; columns: {', '.join(pieces)}\n")
top = table.sort_values("rating_total", ascending=False).head(20)
print("Top 20 as published, points per 100")
print(top[["player_name", "poss_off", "rating_off", "rating_def", "rating_total", "pair total", "pair moved",
           "final total", "final moved"]].round(3).to_string(index=False))
regular = table[table.poss_off >= 250]
big = regular[regular["final moved"].abs() > 0.3].sort_values("final moved")
print(f"\nEvery regular, 250+ offensive possessions, moved more than 0.3 by the final set: {len(big)} of {len(regular)}")
print(big[["player_name", "poss_off", "final moved", "pair moved", *pieces]].round(3).to_string(index=False))
rows = []
few = table[table.poss_off < 150]
for arm in ("pair", "final"):
    m = few[f"{arm} moved"]
    rows.append({"set": arm, "count": len(few), "median move": m.median(), "median absolute": m.abs().median(),
                 "90th percentile absolute": m.abs().quantile(0.9), "largest absolute": m.abs().max(),
                 "raised": int((m > 0.1).sum()), "lowered": int((m < -0.1).sum())})
print("\nPlayers under 150 offensive possessions")
print(pd.DataFrame(rows).round(3).to_string(index=False))
five = few.assign(a=few["final moved"].abs()).sort_values("a", ascending=False).head(5)
print(five[["player_name", "poss_off", "final moved", "pair moved", *pieces]].round(3).to_string(index=False))
for arm in ("pair", "final"):
    m = table[f"{arm} moved"].abs()
    print(f"{arm}: every player moved more than 0.1: {int((m > 0.1).sum())} of {len(table)}; regulars more than "
          f"0.3: {int((m[table.poss_off >= 250] > 0.3).sum())}")
