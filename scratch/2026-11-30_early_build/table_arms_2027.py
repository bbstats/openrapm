"""Read-only: 2026-27 four ways, each built by `openrapm build --seasons 2027` on the same data (night.sh and
gap_rest.sh): the shipped rating (`early_tbl_off`), the missed-games gap alone (`early_tbl_gap`), the two-point pair
alone (`early_tbl_pair`) and both (`early_tbl_on`).  The top 20 as published beside each, who enters and leaves it
under the gap alone and under both, and every player the gap alone moves by more than a point.  Writes
outputs/early_build/table_arms_2027.csv.

    python scratch/2026-11-30_early_build/table_arms_2027.py
"""
import sys

import pandas as pd

from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
out = resolve(load_config(), "outputs")


def table(name: str) -> pd.DataFrame:
    frame = pd.read_parquet(out / f"season_ratings_{name}.parquet")
    return frame[frame.season == 2027].set_index("player_id")


off = table("early_tbl_off")
arms = {"gap_alone": table("early_tbl_gap"), "pair_alone": table("early_tbl_pair"), "both_fixes": table("early_tbl_on")}
both = pd.DataFrame({"player": off.player_name, "possessions": off.poss_off.round().astype(int),
                     "published": off.rating_total})
for name, frame in arms.items():
    both[name] = frame.rating_total.reindex(off.index)
    both[f"moved_{name}"] = both[name] - both.published
both.to_csv(out / "early_build" / "table_arms_2027.csv")
show = ["player", "possessions", "published", "gap_alone", "moved_gap_alone", "both_fixes", "moved_both_fixes"]
print("The top 20 as published")
print(both.sort_values("published", ascending=False).head(20)[show].round(2).to_string(index=False))
top = set(both.sort_values("published", ascending=False).head(20).index)
for name in ("gap_alone", "both_fixes"):
    after = set(both.sort_values(name, ascending=False).head(20).index)
    print(f"\n{name}: come in " + ", ".join(f"{both.player[i]} {both[name][i]:.2f} on {both.possessions[i]}"
                                             for i in after - top)
          + "; leave " + ", ".join(f"{both.player[i]} {both.published[i]:.2f} to {both[name][i]:.2f}"
                                    for i in top - after))
    moved = both[f"moved_{name}"]
    regulars, bench = both.possessions >= 250, both.possessions < 150
    print(f"  moved by more than 0.1: {(moved.abs() > 0.1).sum()} of {len(both)}; by more than 0.5: "
          f"{(moved.abs() > 0.5).sum()}; by more than a point: {(moved.abs() > 1).sum()}; 250 or more possessions, "
          f"median size {moved[regulars].abs().median():.3f}; under 150, median {moved[bench].median():+.3f}; the 20 "
          f"highest as published, mean {moved[both.sort_values('published', ascending=False).head(20).index].mean():+.3f}")
print("\nEvery player the gap alone moves by more than a point")
big = both[both.moved_gap_alone.abs() > 1.0].sort_values("moved_gap_alone", ascending=False)
print(big[show].round(2).to_string(index=False))
print("\nPlayers under 150 offensive possessions the gap alone moves by more than a point")
low = big[big.possessions < 150]
print(low[show].round(2).to_string(index=False) if len(low) else "none")
print("\nThe largest falls under the gap alone")
print(both.sort_values("moved_gap_alone").head(8)[show].round(2).to_string(index=False))
