"""Read-only: today's season-so-far folds rebuilt for experiment 149's early reading, `rd143_cut<NN>`, against
experiment 146's published arm, `early_gap_cut<NN>`, for 2018-2026: the players files' shared columns and the
held-back games' files.  The two were built with the same flags, the first by this checkout's code and the second by
the side checkout's before it was merged, so every number the published build reads should be the same.

Two kinds of column are named and not compared, and neither may be read by the published build:
  - a column only today's file has: the two matchup inputs and their shuffled copies, which the season panel has held
    since experiment 148;
  - a column missing in every row of one file and filled in the other: experiment 120's eight matchup columns
    (features.MATCHUP_GAME_INPUTS), which the side checkout's files hold as missing and today's hold filled.
Exits 1 when a compared number is 1e-9 away, a file is missing, or a column of either kind is in the published
box-score prior's list or the published Box Adj list.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/early149_same.py 25
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm import features, second_prior
from openrapm.settings import PRODUCT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from samefolds147b import held_back_gap  # noqa: E402

WITHIN = Path("outputs/within")
SAME = 1e-9
KEYS = ["player_id", "side"]


def published_inputs() -> set:
    """Every column name the published box-score prior or the published Box Adj reads."""
    prior = features.FEATURE_SETS[PRODUCT.prior.feature_set]
    return set(prior["O"]) | set(prior["D"]) | set(second_prior.INPUT_SETS[PRODUCT.prior.second_prior_inputs])


def shared_gap(mine: Path, other: Path) -> tuple:
    """(largest difference in a compared numeric column, the columns only one file has, the columns missing in every
    row of one file and filled in the other)."""
    a, b = pd.read_parquet(mine), pd.read_parquet(other)
    only = set(a.columns) ^ set(b.columns)
    if len(a) != len(b):
        return float("inf"), only, set()
    both = a.merge(b, on=KEYS, suffixes=("_mine", "_other"))
    if len(both) != len(a):
        return float("inf"), only, set()
    worst, one_sided = 0.0, set()
    for column in a.columns:
        if column in KEYS or column not in b.columns or not pd.api.types.is_numeric_dtype(a[column]):
            continue
        left = both[f"{column}_mine"].to_numpy(float)
        right = both[f"{column}_other"].to_numpy(float)
        if np.isnan(left).all() != np.isnan(right).all():
            one_sided.add(column)
            continue
        if not np.array_equal(np.isnan(left), np.isnan(right)):
            return float("inf"), only, one_sided
        if np.isfinite(left).any():
            worst = max(worst, float(np.nanmax(np.abs(left - right))))
    return worst, only, one_sided


def main(cut: str) -> int:
    mine, published = WITHIN / f"rd143_cut{cut}", WITHIN / f"early_gap_cut{cut}"
    worst, compared, missing, extra, one_sided = 0.0, 0, 0, set(), set()
    for season in range(2018, 2027):
        for path in sorted(mine.glob(f"players_{season}_r*_f*.parquet")):
            test = path.name.replace("players_", "test_").replace(".parquet", ".npz")
            if not (published / path.name).exists() or not (published / test).exists():
                missing += 1
                continue
            gap, only, sided = shared_gap(path, published / path.name)
            worst = max(worst, gap, held_back_gap(mine / test, published / test))
            extra |= only
            one_sided |= sided
            compared += 1
    read = sorted((extra | one_sided) & published_inputs())
    ok = compared == 9 and not missing and worst < SAME and not read
    print(f"{'ok' if ok else 'DIFFERENT'}: rd143_cut{cut} against early_gap_cut{cut}, {compared} folds of 2018-2026 "
          f"compared, {missing} without a twin, largest difference in a compared column {worst:.1e}; "
          f"{len(extra)} columns in one file alone, {len(one_sided)} missing in every row of one file and filled in "
          f"the other, of which the published build reads {len(read)} {read}")
    print(f"    in one file alone: {sorted(extra)}")
    print(f"    missing in one file, filled in the other: {sorted(one_sided)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv[1]))
