"""Read-only: 2026-27's top 20 as shipped, moved by the four early columns and by the two-point pair alone.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/pair_table.py
"""
import sys

import pandas as pd

from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
D = resolve(load_config(), "outputs") / "direct" / "early"
read = {arm: pd.read_parquet(D / f"rated_2027_{arm}.parquet").set_index("player_id")
        for arm in ("shipped", "early", "pair")}
table = read["shipped"][["player_name", "poss_off", "rating_off", "rating_def", "rating_total"]].copy()
table["four inputs: total"] = read["early"].rating_total.reindex(table.index)
table["four inputs: moved"] = table["four inputs: total"] - table.rating_total
table["pair: total"] = read["pair"].rating_total.reindex(table.index)
table["pair: moved"] = table["pair: total"] - table.rating_total
print(table.sort_values("rating_total", ascending=False).head(20).round(3).to_string(index=False))
regular = table[table.poss_off >= 250]
for arm in ("four inputs", "pair"):
    moved = regular[f"{arm}: moved"].abs()
    print(f"{arm}, 250+: median absolute move {moved.median():.3f}, largest {moved.max():.3f}, moved over 0.1 "
          f"{int((moved > 0.1).sum())} of {len(regular)}; every player over 0.1 "
          f"{int((table[f'{arm}: moved'].abs() > 0.1).sum())} of {len(table)}")
new_top = table.sort_values("pair: total", ascending=False).head(20)
print("in the pair's top 20 and not the shipped one: " + ", ".join(
    set(new_top.player_name) - set(table.sort_values("rating_total", ascending=False).head(20).player_name)))
