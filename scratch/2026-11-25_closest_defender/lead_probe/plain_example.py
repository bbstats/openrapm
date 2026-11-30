"""Plain numbers for the owner: how often shots go in by the defender's distance range, with the true range and
with the range placed from the NBA's per-quarter counts.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/lead_probe/plain_example.py

2014-15 has both the truth (the shot log) and the placed range; 2025-26 has only the placed range.  "Placed" is the
most likely of the four ranges from the season agent's chances (attempts only, no per-shot truth used).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent.parent
RANGES = ["0-2 ft", "2-4 ft", "4-6 ft", "6+ ft"]
CHANCES = ["free_b0_2", "free_b2_4", "free_b4_6", "free_b6p"]
GROUPS = {"rim": ["rim"], "other twos": ["paint", "mid", "long_two"], "threes": ["corner_three", "above_break_three"]}


def table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    out = frame.groupby(column).made.agg(shots="size", make_pct="mean")
    out["share"] = out.shots / out.shots.sum()
    out["make_pct"] = (100 * out.make_pct).round(1)
    out["share"] = (100 * out.share).round(1)
    return out.reindex(RANGES)


per_shot = pd.read_parquet(BASE / "season" / "out" / "2015_162d_per_shot.parquet")
truth = pd.read_parquet(BASE / "shared" / "shotlog_2015_full_joined.parquet")
both = truth.merge(per_shot[["game_id", "action_number", "has_counts", "forced", *CHANCES]],
                   on=["game_id", "action_number"])
both = both[both.has_counts.astype(bool)].copy()
both["true_range"] = np.array(RANGES)[np.digitize(both.def_dist.to_numpy(), [2, 4, 6])]
both["placed_range"] = np.array(RANGES)[both[CHANCES].to_numpy().argmax(axis=1)]
print(f"2014-15: {len(both)} shots with truth and counts")
for name, spots in GROUPS.items():
    part = both[both.spot.isin(spots)]
    print(f"\n2014-15 {name}: {len(part)} shots, {100 * part.made.mean():.1f}% made")
    side = pd.concat([table(part, "true_range").add_prefix("true_"), table(part, "placed_range").add_prefix("placed_")],
                     axis=1)
    print(side.to_string())
    sure = part[part.forced.astype(bool)]
    print(f"  shots whose range the counts force outright: {len(sure)}; their placed range is the true one "
          f"{100 * (sure.placed_range == sure.true_range).mean():.1f}% of the time")

modern = pd.read_parquet(BASE / "season" / "out" / "2026_164d_per_shot.parquet")
modern = modern[modern.has_counts.astype(bool)].copy()
modern["placed_range"] = np.array(RANGES)[modern[CHANCES].to_numpy().argmax(axis=1)]
for name, spots in GROUPS.items():
    part = modern[modern.spot.isin(spots)]
    print(f"\n2025-26 {name}: {len(part)} shots, {100 * part.made.mean():.1f}% made")
    print(table(part, "placed_range").add_prefix("placed_").to_string())
