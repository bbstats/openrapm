"""Experiment 151's season-so-far fold sets against experiment 150's: every column the two share equal on every
player file, and the estimate's four columns filled (notes/DECISIONS.md, "Experiment 151: the season so far").

    .venv/Scripts/python scratch/2026-12-10_body_estimate/cutcheck151.py est151a_cut25_held oncourt150_cut25_held

Exit status 1 on any gap, so the driver stops before it builds on a fold set that is not experiment 150's plus the
four columns."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ESTIMATE = ["height_in_from_stats", "weight_lb_from_stats",
            "height_in_from_stats_shuffled", "weight_lb_from_stats_shuffled"]
KEYS = ["side", "player_id", "season"]


def compare(new: pd.DataFrame, old: pd.DataFrame, name: str) -> tuple[float, list]:
    """The largest gap over the columns both files hold, and what is wrong."""
    problems = [f"{name}: {col} missing" for col in old.columns if col not in new.columns]
    problems += [f"{name}: {col} not filled" for col in ESTIMATE if col not in new.columns or new[col].isna().any()]
    if len(new) != len(old):
        return 0.0, problems + [f"{name}: {len(new)} rows against {len(old)}"]
    if all(key in old.columns for key in KEYS):
        new, old = new.set_index(KEYS).sort_index(), old.set_index(KEYS).sort_index()
        if not new.index.equals(old.index):
            return 0.0, problems + [f"{name}: other players"]
    worst = 0.0
    for col in [c for c in old.columns if c in new.columns]:
        a, b = new[col], old[col]
        if pd.api.types.is_numeric_dtype(b) and pd.api.types.is_numeric_dtype(a):
            x, y = a.to_numpy(float), b.to_numpy(float)
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                problems.append(f"{name}: {col} missing on other rows")
                continue
            both = ~np.isnan(y)
            gap = float(np.max(np.abs(x[both] - y[both]))) if both.any() else 0.0
            worst = max(worst, gap)
            if gap > 1e-9:
                problems.append(f"{name}: {col} largest gap {gap:.3g}")
        elif not a.astype(str).equals(b.astype(str)):
            problems.append(f"{name}: {col} differs")
    return worst, problems


def main() -> int:
    new_dir, old_dir = (Path("outputs/within") / tag for tag in sys.argv[1:3])
    files = sorted(path.name for path in old_dir.glob("players_*.parquet"))
    worst, problems = 0.0, []
    for name in files:
        if not (new_dir / name).exists():
            problems.append(f"{name} missing")
            continue
        gap, found = compare(pd.read_parquet(new_dir / name), pd.read_parquet(old_dir / name), name)
        worst, problems = max(worst, gap), problems + found
    print(f"{new_dir.name} against {old_dir.name}: {len(files)} player files, largest gap {worst:.3g}, "
          f"{len(problems)} problems")
    for line in problems[:25]:
        print("  ", line)
    return 1 if problems or not files else 0


if __name__ == "__main__":
    sys.exit(main())
