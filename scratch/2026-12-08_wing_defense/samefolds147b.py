"""Read-only: the rebuild's within-season folds beside the two builds they should equal.  A fold's players file holds
each player's step-3 parts on the fold's fit games, before step 4.

- a fold of a season from 2018 on: the first build's (`wing147`), since the line of such a season is the first build's
- a fold of a season before 2018: today's (`rd143`), since such a season is solved without the two inputs

Prints, by season, the folds compared and the largest difference in any numeric column of the players files, and the
same for the held-back games' file (the .npz).  Exits 1 when a difference is 1e-6 or more or a fold is missing.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/samefolds147b.py [--name wing147b]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SAME = 1e-6
WITHIN = Path("outputs/within")


def folder(name: str, season: int) -> Path:
    """The chain's folds: 1997-2016 under <name>_early, 2017-2026 under <name>_within."""
    return WITHIN / f"{name}_{'early' if season <= 2016 else 'within'}"


def players_gap(mine: Path, other: Path) -> float:
    a, b = pd.read_parquet(mine), pd.read_parquet(other)
    if len(a) != len(b) or list(a.columns) != list(b.columns):
        return float("inf")
    numeric = [column for column in a.columns if pd.api.types.is_numeric_dtype(a[column])]
    left, right = a[numeric].to_numpy(float), b[numeric].to_numpy(float)
    if not np.array_equal(np.isnan(left), np.isnan(right)):
        return float("inf")
    gap = np.nanmax(np.abs(left - right)) if left.size else 0.0
    return float(gap)


def held_back_gap(mine: Path, other: Path) -> float:
    # the builds' own files, written by `openrapm folds`; some arrays hold game ids as objects
    with np.load(mine, allow_pickle=True) as a, np.load(other, allow_pickle=True) as b:
        if sorted(a.files) != sorted(b.files):
            return float("inf")
        worst = 0.0
        for key in a.files:
            left, right = a[key], b[key]
            if left.shape != right.shape:
                return float("inf")
            if left.dtype != object and np.issubdtype(left.dtype, np.number):
                both_nan = np.isnan(left.astype(float)) & np.isnan(right.astype(float))
                gap = np.abs(left.astype(float) - right.astype(float))
                worst = max(worst, float(np.nanmax(np.where(both_nan, 0.0, gap))) if gap.size else 0.0)
            elif not np.array_equal(left, right):
                return float("inf")
        return worst


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--name", default="wing147b")
    parser.add_argument("--first", default="wing147")
    parser.add_argument("--today", default="rd143")
    args = parser.parse_args()
    rows = []
    for season in range(1997, 2027):
        other = args.first if season >= 2018 else args.today
        mine_dir, other_dir = folder(args.name, season), folder(other, season)
        files = sorted(mine_dir.glob(f"players_{season}_r*_f*.parquet"))
        gaps, held, missing = [], [], 0
        for path in files:
            twin = other_dir / path.name
            test, test_twin = mine_dir / path.name.replace("players_", "test_").replace(".parquet", ".npz"), None
            test_twin = other_dir / test.name
            if not twin.exists() or not test.exists() or not test_twin.exists():
                missing += 1
                continue
            gaps.append(players_gap(path, twin))
            held.append(held_back_gap(test, test_twin))
        rows.append({"season": season, "against": other, "folds": len(files), "missing": missing,
                     "players": max(gaps, default=float("inf")), "held_back": max(held, default=float("inf"))})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format="%.2e"))
    worst = float(max(table.players.max(), table.held_back.max()))
    bad = table[(table.missing > 0) | (table.folds == 0) | (table.players >= SAME) | (table.held_back >= SAME)]
    print(f"\nlargest difference {worst:.2e}; seasons that fail: {bad.season.tolist()}")
    print("every fold of 2018 on is the first build's and every fold before 2018 is today's" if not len(bad)
          else "THE FOLDS DIFFER")
    return 1 if len(bad) else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
