"""After the switch of experiment 149: a season built alone on the shipped settings, with no flag and config.yaml as
it stands, must be the full build's row, product149's, which was built by flags and the side config.  It shows the
settings, the config key and the published step-3 table a season in progress holds its prior scales at say what the
full build's flags said.

    check149_defaults.py NAME SEASON      exit 1 when a number of season_ratings_NAME* is more than 1e-9 from
                                          product149's rows of SEASON, or a player is missing on either side
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
LIMIT = 1e-9


def gap(mine: pd.DataFrame, theirs: pd.DataFrame) -> tuple[float, str]:
    """(the largest difference in a numeric column, the column), rows matched on player."""
    if sorted(mine.player_id) != sorted(theirs.player_id) or list(mine.columns) != list(theirs.columns):
        return float("inf"), "players or columns"
    a, b = mine.set_index("player_id").sort_index(), theirs.set_index("player_id").sort_index()
    worst, where = 0.0, ""
    for column in a.columns:
        if not pd.api.types.is_numeric_dtype(a[column]):
            if not a[column].equals(b[column]):
                return float("inf"), column
            continue
        x, y = a[column].to_numpy(float), b[column].to_numpy(float)
        if (np.isnan(x) != np.isnan(y)).any():
            return float("inf"), column
        diff = float(np.nanmax(np.abs(x - y))) if len(x) and not np.isnan(x).all() else 0.0
        if diff > worst:
            worst, where = diff, column
    return worst, where


def main(name: str, season: int) -> int:
    bad = 0
    for suffix in ("_step3", "_step4", "", "_regular"):
        mine = pd.read_parquet(OUT / f"season_ratings_{name}{suffix}.parquet")
        theirs = pd.read_parquet(OUT / f"season_ratings_product149{suffix}.parquet")
        mine, theirs = mine[mine.season == season], theirs[theirs.season == season]
        worst, where = gap(mine, theirs)
        print(f"{season} season_ratings_{name}{suffix}: {len(mine)} rows against {len(theirs)}, largest difference "
              f"{worst:.1e} {where}")
        bad += not worst <= LIMIT
    for stem in ("season_ratings_{}_step4_multipliers.csv", "wins_{}_seasons.csv"):
        mine, theirs = (pd.read_csv(OUT / "csv" / stem.format(key)) for key in (name, "product149"))
        mine, theirs = mine[mine.season == season], theirs[theirs.season == season]
        numeric = [c for c in mine.columns if pd.api.types.is_numeric_dtype(mine[c])]
        x, y = mine[numeric].to_numpy(float), theirs[numeric].to_numpy(float)
        # a season in progress has no points per win yet: missing in the same place is the same
        both = np.isnan(x) & np.isnan(y)
        worst = float(np.abs(np.where(both, 0.0, x - y)).max())
        words = [c for c in mine.columns if c not in numeric]
        same = all(mine[c].tolist() == theirs[c].tolist() for c in words)
        print(f"{season} {stem.format(name)}: largest difference {worst:.1e}; {words} the same {same}")
        bad += not (worst <= LIMIT and same)
    print(f"ok: {season} built alone on the shipped settings is the full build's" if not bad
          else f"DIFFERENT: {bad} files of {season}")
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], int(sys.argv[2])))
