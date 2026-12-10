"""Experiment 150's preflight (notes/DECISIONS.md, "Experiment 150"): one season rated alone today, at the shipped
lists and without Box Adj, against the same season of the base the shipped line was fitted on, `rebuilt_base`
(2026-11-17).  Equal rows say nothing in the data or the code moved since, so `oncourt150_base` against `rebuilt_base`
measures the box-score prior's lists alone.  After scratch/2026-12-08_wing_defense/stitch148.py's `same`.

    .venv/Scripts/python -I scratch/2026-12-10_no_body/same150.py NAME REFERENCE SEASON

Compares outputs/season_ratings_<NAME>_step3.parquet with the SEASON rows of season_ratings_<REFERENCE>_step3.parquet,
every column; a name column is reported, not compared.  Exit 0 when every number agrees to 1e-9, else 1.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "outputs"
KEYS = ["season", "player_id"]


def main(name: str, reference: str, season: int) -> int:
    mine = pd.read_parquet(OUT / f"season_ratings_{name}_step3.parquet")
    other = pd.read_parquet(OUT / f"season_ratings_{reference}_step3.parquet")
    other = other[other.season == season]
    if set(mine.season) != {season}:
        print(f"FAILED {name} holds seasons {sorted(set(mine.season))}, not {season} alone")
        return 1
    if list(mine.columns) != list(other.columns):
        print(f"FAILED the columns differ: only in {name} {sorted(set(mine.columns) - set(other.columns))}, only in "
              f"{reference} {sorted(set(other.columns) - set(mine.columns))}")
        return 1
    a = mine.sort_values(KEYS).reset_index(drop=True)
    b = other.sort_values(KEYS).reset_index(drop=True)
    if len(a) != len(b) or not (a[KEYS].to_numpy() == b[KEYS].to_numpy()).all():
        print(f"FAILED the rows differ: {len(a)} in {name} against {len(b)} in {reference}")
        return 1
    worst, where = 0.0, ""
    for column in a.columns:
        if a[column].dtype.kind not in "fiu":
            other_text = a[column].astype(str) != b[column].astype(str)
            if other_text.any():
                print(f"note: {column} differs on {int(other_text.sum())} rows, e.g. "
                      f"{a.loc[other_text, column].iloc[0]!r} against {b.loc[other_text, column].iloc[0]!r}")
            continue
        left, right = a[column].to_numpy(float), b[column].to_numpy(float)
        if not (np.isnan(left) == np.isnan(right)).all():
            print(f"FAILED {column}: missing in different rows")
            return 1
        gap = float(np.nanmax(np.abs(left - right))) if np.isfinite(left).any() else 0.0
        if gap > worst:
            worst, where = gap, column
    ok = worst < 1e-9
    print(f"{'ok' if ok else 'FAILED'}: {season} rated alone as {name} against {reference}'s step 3, {len(a)} rows, "
          f"{a.shape[1]} columns, largest gap {worst:.1e}{(' in ' + where) if where else ''}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], int(sys.argv[3])))
