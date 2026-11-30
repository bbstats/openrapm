"""The lead's table for the owner: today's 2026-27 top 20 as published, with the two-point pair's early columns, and
with all four, from the `early` agent's rated tables.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/lead_probe/pair_top20.py

Also checks the "shipped" table against the published file, and counts the movers under the pair.
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "direct" / "early"


def totals(name: str) -> pd.DataFrame:
    table = pd.read_parquet(OUT / name)
    table = table[table.season == 2027] if "season" in table.columns else table
    table = table[["player_id", "rating_off", "rating_def", "poss_off"]].copy()
    table["total"] = table.rating_off + table.rating_def
    return table.set_index("player_id")


published = pd.read_parquet(ROOT / "outputs" / "season_ratings_product.parquet")
published = published[published.season == 2027].set_index("player_id")
shipped, pair, four = totals("rated_2027_shipped.parquet"), totals("rated_2027_pair.parquet"), totals("rated_2027_early.parquet")
gap = (shipped.total - (published.rating_off + published.rating_def)).abs().max()
print(f"the agent's shipped table against the published file: largest gap {gap:.2e} over {len(shipped)} players")

names = pd.read_csv(OUT / "table_2027.csv").set_index("player_id").player_name
both = pd.DataFrame({"player": names, "possessions": shipped.poss_off, "now": shipped.total, "pair": pair.total,
                     "four": four.total})
both["moved_pair"] = both.pair - both.now
both["moved_four"] = both.four - both.now
top = both.sort_values("now", ascending=False).head(20)
print(top[["player", "possessions", "now", "pair", "moved_pair", "four", "moved_four"]].round(2).to_string(index=False))
print("\ntop 20 under the pair:")
after = both.sort_values("pair", ascending=False).head(20)
print(", ".join(f"{row.player} {row.pair:.2f}" for row in after.itertuples()))
regulars = both[both.possessions >= 250]
print(f"\nmoved by more than 0.1 under the pair: {(both.moved_pair.abs() > 0.1).sum()} of {len(both)}; regulars' median "
      f"move {regulars.moved_pair.abs().median():.3f}, largest {regulars.moved_pair.abs().max():.3f}")
print("largest moves under the pair, 250 or more offensive possessions:")
print(regulars.sort_values("moved_pair").head(6)[["player", "now", "pair", "moved_pair"]].round(2).to_string(index=False))
print(regulars.sort_values("moved_pair").tail(6)[["player", "now", "pair", "moved_pair"]].round(2).to_string(index=False))
