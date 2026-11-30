"""Read-only: 2026-27 as published, with the two-point pair, and with the final set of ext_read.py (notes/DECISIONS.md,
"The rest of Box Adj's line offered an early column").

Each piece is one early column's part of a player's rating before team totals are held: g(s) x its weight x its
column (a group's column is its inputs times the weights 2027's line gives them), from the inputs the build read
(rate_2027.py's inputs_2027.parquet), times the held prior scale; defense in the published sign, positive good.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/ext_table.py
"""
import json
import sys

import numpy as np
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
found = json.loads((D / "weights_ext_2027.json").read_text())
groups = json.loads((D / "names3.json").read_text())["groups"]
lw = json.loads((D / "line_weights.json").read_text())["2027"]
published = pd.read_parquet(OUT / "season_ratings_product.parquet")
published = published[published.season == 2027].set_index("player_id")
pair = pd.read_parquet(D / "rated_2027_pair.parquet").set_index("player_id")
final = pd.read_parquet(D / "rated_2027_ext.parquet").set_index("player_id")
inputs = pd.read_parquet(D / "inputs_2027.parquet")
inputs = {side: part.drop(columns="side").set_index("player_id") for side, part in inputs.groupby("side")}
scale = {"O": float(published.prior_scale_off.iloc[0]), "D": -float(published.prior_scale_def.iloc[0])}

table = published[["player_name", "poss_off", "rating_off", "rating_def", "rating_total"]].copy()
table["pair total"] = pair.rating_total.reindex(table.index)
table["pair moved"] = table["pair total"] - table.rating_total
table["final off"] = final.rating_off.reindex(table.index)
table["final def"] = final.rating_def.reindex(table.index)
table["final total"] = final.rating_total.reindex(table.index)
table["final moved"] = table["final total"] - table.rating_total
pieces = []
for (kind, side, name), w in zip(found["columns"], found["early_weights"]):
    members = {name: 1.0} if kind == "input" else {n: lw[f"{side}:{n}"] for n in groups[name]}
    column = sum(m * inputs[side][n] for n, m in members.items())
    label = f"{'O' if side == 'O' else 'D'} {'group ' if kind == 'group' else ''}{name}"
    table[label] = (g * w * scale[side] * column).reindex(table.index)
    pieces.append(label)
table.to_csv(D / "ext_table_2027.csv")
print(f"fade {g:.4f}; final set: {', '.join(pieces)}\n")

check = (final.rating_total.reindex(published.index) - published.rating_total).abs()
print(f"the final set's table against the published one: {int((check > 0.1).sum())} players move more than 0.1")
top = table.sort_values("rating_total", ascending=False).head(20)
print("Top 20 as published, points per 100")
print(top[["player_name", "poss_off", "rating_off", "rating_def", "rating_total", "pair total", "pair moved",
           "final total", "final moved"]].round(3).to_string(index=False))
for arm in ("pair", "final"):
    moved = table[f"{arm} moved"].abs()
    regular_moved = moved[table.poss_off >= 250]
    print(f"{arm}: more than 0.1 {int((moved > 0.1).sum())} of {len(table)}; 250+: median "
          f"{regular_moved.median():.3f}, largest {regular_moved.max():.3f}")
regular = table[table.poss_off >= 250]
cols = ["player_name", "poss_off", *pieces, "final moved", "pair moved"]
print("\nLargest movers under the final set, 250+, with each column's piece before team totals are held")
print("lowered\n" + regular.sort_values("final moved").head(10)[cols].round(3).to_string(index=False))
print("raised\n" + regular.sort_values("final moved", ascending=False).head(10)[cols].round(3).to_string(index=False))
print("mean absolute piece, 250+: " + ", ".join(f"{p} {regular[p].abs().mean():.3f}" for p in pieces))
rows = []
for name, part in (("under 150", table[table.poss_off < 150]), ("250 and over", regular)):
    for arm in ("pair", "final"):
        m = part[f"{arm} moved"].abs()
        rows.append({"players": name, "set": arm, "count": len(part), "median": m.median(),
                     "90th percentile": m.quantile(0.9), "largest": m.max(), "over 0.1": int((m > 0.1).sum())})
print("\nFew possessions against regulars, absolute movement in total")
print(pd.DataFrame(rows).round(3).to_string(index=False))
few = table[table.poss_off < 150].assign(a=lambda t: t["final moved"].abs()).sort_values("a", ascending=False)
print(few.head(5)[["player_name", "poss_off", *pieces, "final moved"]].round(3).to_string(index=False))
