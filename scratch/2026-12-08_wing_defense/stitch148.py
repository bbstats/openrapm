"""Experiment 148: the seasons before 2018 kept as today's (notes/DECISIONS.md, "Experiment 148", Seasons).

    stitch148.py same NAME SEASON   outputs/season_ratings_<NAME>_step3.parquet, one season rated alone, against the
                                    incumbent's step-3 rows of that season: the preflight, every column, exit 1 if not
    stitch148.py table ARM          outputs/season_ratings_<ARM>_own_step3.parquet, the arm's own step-3 rows of
                                    2018-2026, under the incumbent's step-3 rows of 1997-2017, written as
                                    outputs/season_ratings_<ARM>_step3.parquet
    stitch148.py folds ARM          outputs/within/rd143_early copied to <ARM>_early, and rd143_within's 2017 files to
                                    <ARM>_within, where the arm's own folds of 2018-2026 are built next

The incumbent is rd143.  Nothing of the incumbent's is changed.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
INCUMBENT = "rd143"
FIRST_OWN = 2018
KEYS = ["season", "player_id"]


def same(name: str, season: int) -> int:
    mine = pd.read_parquet(OUT / f"season_ratings_{name}_step3.parquet")
    today = pd.read_parquet(OUT / f"season_ratings_{INCUMBENT}_step3.parquet")
    today = today[today.season == season]
    assert set(mine.season) == {season}, sorted(set(mine.season))
    if list(mine.columns) != list(today.columns):
        print(f"FAILED the columns differ: only here {sorted(set(mine.columns) - set(today.columns))}, only in the "
              f"incumbent's {sorted(set(today.columns) - set(mine.columns))}")
        return 1
    a = mine.sort_values(KEYS).reset_index(drop=True)
    b = today.sort_values(KEYS).reset_index(drop=True)
    if len(a) != len(b) or not (a[KEYS].to_numpy() == b[KEYS].to_numpy()).all():
        print(f"FAILED the rows differ: {len(a)} against the incumbent's {len(b)}")
        return 1
    worst, where = 0.0, ""
    for column in a.columns:
        if a[column].dtype.kind not in "fiu":
            # a name is read from the names table, which the morning job refreshes: reported, not a rating
            other = a[column].astype(str) != b[column].astype(str)
            if other.any():
                print(f"note: {column} differs on {int(other.sum())} rows, e.g. "
                      f"{a.loc[other, column].iloc[0]!r} against {b.loc[other, column].iloc[0]!r}")
            continue
        left, right = a[column].to_numpy(float), b[column].to_numpy(float)
        if not (np.isnan(left) == np.isnan(right)).all():
            print(f"FAILED {column}: missing values in other rows")
            return 1
        gap = float(np.nanmax(np.abs(left - right))) if np.isfinite(left).any() else 0.0
        if gap > worst:
            worst, where = gap, column
    ok = worst < 1e-9
    print(f"{'ok' if ok else 'FAILED'}: {season} rated alone as {name} against {INCUMBENT}'s step 3, {len(a)} rows, "
          f"{a.shape[1]} columns, largest gap {worst:.1e} {('in ' + where) if where else ''}")
    return 0 if ok else 1


def table(arm: str) -> int:
    own = pd.read_parquet(OUT / f"season_ratings_{arm}_own_step3.parquet")
    today = pd.read_parquet(OUT / f"season_ratings_{INCUMBENT}_step3.parquet")
    assert sorted(set(own.season)) == list(range(FIRST_OWN, 2027)), sorted(set(own.season))
    assert list(own.columns) == list(today.columns), (set(own.columns) ^ set(today.columns))
    late = today[today.season >= FIRST_OWN]
    assert len(own) == len(late) and set(map(tuple, own[KEYS].to_numpy())) == set(map(tuple, late[KEYS].to_numpy())), \
        "the arm rates other players than the incumbent does"
    out = pd.concat([today[today.season < FIRST_OWN], own], ignore_index=True)
    out = out.astype(today.dtypes.to_dict()).sort_values("season", kind="mergesort").reset_index(drop=True)
    out.to_parquet(OUT / f"season_ratings_{arm}_step3.parquet", index=False)
    print(f"wrote season_ratings_{arm}_step3.parquet: {len(out):,} rows, {(out.season < FIRST_OWN).sum():,} of "
          f"1997-{FIRST_OWN - 1} from {INCUMBENT}, {len(own):,} of {FIRST_OWN}-2026 the arm's own")
    return 0


def folds(arm: str) -> int:
    within = OUT / "within"
    early, late = within / f"{arm}_early", within / f"{arm}_within"
    for folder in (early, late):
        if folder.exists() and any(folder.iterdir()):
            print(f"FAILED {folder} already holds files; remove it or pick another name")
            return 1
    shutil.copytree(within / f"{INCUMBENT}_early", early, dirs_exist_ok=True)
    late.mkdir(parents=True, exist_ok=True)
    copied = 0
    for path in sorted((within / f"{INCUMBENT}_within").iterdir()):
        if f"_{FIRST_OWN - 1}" in path.name:
            shutil.copy2(path, late / path.name)
            copied += 1
    print(f"copied {INCUMBENT}_early to {early.name}: {sum(1 for _ in early.iterdir())} files; {copied} files of "
          f"{FIRST_OWN - 1} to {late.name}")
    assert copied == 12 * 3 + 3, copied          # 12 folds x (fold, players, test) + folds, players_all, reproduce
    return 0


if __name__ == "__main__":
    what, name = sys.argv[1], sys.argv[2]
    if what == "same":
        raise SystemExit(same(name, int(sys.argv[3])))
    raise SystemExit({"table": table, "folds": folds}[what](name))
