"""Read-only: 2026-27 as the morning job rates it against the same build with the early columns on, built one after
the other on the same data by `openrapm build --seasons 2027 --name ...` (night.sh): `early_tbl_off`, the shipped
rating; `early_tbl_on`, `--early-columns rd143_so_far`; `early_tbl_pair`, the two-point pair alone, when it is there.

Prints the top 20 as published and with both fixes, who enters and leaves it, how far players move, every player
under 150 offensive possessions who moves by more than a point, and where the movement sits in the Detail view's
columns.  Writes outputs/early_build/table_2027.csv, one row a player.

    python scratch/2026-11-30_early_build/table_2027.py
"""
import sys

import numpy as np
import pandas as pd

from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
cfg = load_config()
out = resolve(cfg, "outputs")
KEEP = ["player_id", "player_name", "poss_off", "rating_off", "rating_def", "rating_total", "prior_off", "prior_def",
        "u_off", "u_def", "box_adj_off", "box_adj_def"]


def table(name: str) -> pd.DataFrame:
    frame = pd.read_parquet(out / f"season_ratings_{name}.parquet")
    return frame[frame.season == 2027][KEEP].set_index("player_id")


off, on = table("early_tbl_off"), table("early_tbl_on")
published = table("product")
gap = (off.rating_total - published.rating_total.reindex(off.index)).abs().max()
print(f"the shipped rating built here against the table under the published name, 2026-27: largest gap {gap:.1e} over "
      f"{len(off)} players (0 unless the data moved between the two builds)")
assert set(off.index) == set(on.index)
on = on.reindex(off.index)
both = pd.DataFrame({"player": off.player_name, "possessions": off.poss_off.round().astype(int),
                     "published": off.rating_total, "both_fixes": on.rating_total})
both["moved"] = both.both_fixes - both.published
both["moved_off"] = on.rating_off - off.rating_off
both["moved_def"] = on.rating_def - off.rating_def
both["moved_box_score"] = (on.prior_off - on.box_adj_off) - (off.prior_off - off.box_adj_off)
both["moved_box_adj"] = on.box_adj_off - off.box_adj_off
both["moved_games_part"] = on.u_off - off.u_off
if (out / "season_ratings_early_tbl_pair.parquet").exists():
    pair = table("early_tbl_pair").reindex(off.index)
    both.insert(3, "pair_alone", pair.rating_total)
both.to_csv(out / "early_build" / "table_2027.csv")
show = [c for c in ("player", "possessions", "published", "pair_alone", "both_fixes", "moved") if c in both.columns]
print("\nThe top 20 as published")
print(both.sort_values("published", ascending=False).head(20)[show].round(2).to_string(index=False))
print("\nThe top 20 with both fixes")
after = both.sort_values("both_fixes", ascending=False).head(20)
print(after[show].round(2).to_string(index=False))
before_ids, after_ids = set(both.sort_values("published", ascending=False).head(20).index), set(after.index)
print("\ncome in: " + ", ".join(f"{both.player[i]} {both.both_fixes[i]:.2f} on {both.possessions[i]}"
                                 for i in after_ids - before_ids))
print("leave: " + ", ".join(f"{both.player[i]} {both.published[i]:.2f} to {both.both_fixes[i]:.2f}"
                             for i in before_ids - after_ids))
regulars, bench = both[both.possessions >= 250], both[both.possessions < 150]
print(f"\n{len(both)} players; moved by more than 0.1: {(both.moved.abs() > 0.1).sum()}; by more than a point: "
      f"{(both.moved.abs() > 1.0).sum()}")
print(f"250 or more offensive possessions, {len(regulars)} players: median move {regulars.moved.abs().median():.3f}, "
      f"largest {regulars.moved.abs().max():.3f}")
print(f"under 150 offensive possessions, {len(bench)} players: median move {bench.moved.median():+.3f}, median size "
      f"{bench.moved.abs().median():.3f}, 90th percentile of size {bench.moved.abs().quantile(0.9):.3f}")
print(f"defense: largest move {both.moved_def.abs().max():.3f}")
print("\nEvery player under 150 offensive possessions who moves by more than a point")
low = bench[bench.moved.abs() > 1.0].sort_values("moved", ascending=False)
print(low[show].round(2).to_string(index=False) if len(low) else "none")
print("\nEvery player who moves by more than a point, any possessions")
big = both[both.moved.abs() > 1.0].sort_values("moved", ascending=False)
print(big[show].round(2).to_string(index=False))
print("\nWhere the offense's movement sits, in the Detail view's columns: largest size over all players")
print(f"  Box score {both.moved_box_score.abs().max():.3f}, Box Adj {both.moved_box_adj.abs().max():.3f}, the games' "
      f"part {both.moved_games_part.abs().max():.3f}")
spread = np.std(both.loc[regulars.index, ["published", "both_fixes"]].to_numpy(), axis=0)
print(f"standard deviation among the {len(regulars)} with 250 or more possessions: published {spread[0]:.3f}, with both "
      f"fixes {spread[1]:.3f}")
