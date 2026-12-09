"""The comparison of preflight147b.sh: 2015's step-3 table on the matchups list with the repair against the incumbent's,
and the incumbent's step 3 through today's step 4 and swap step against the incumbent's table.  Exits 1 when a rating
differs by 1e-6 or more.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/preflight147b.py
"""
import sys

import pandas as pd

SAME = 1e-6
KEYS = ["season", "player_id"]


def gap(new: pd.DataFrame, old: pd.DataFrame, label: str) -> float:
    """The largest difference over the numeric columns both tables have, printed with the column it is in."""
    both = new.merge(old, on=KEYS, suffixes=("", "_old"), how="outer", indicator=True)
    unmatched = int((both._merge != "both").sum())
    columns = [column for column in new.columns
               if column not in KEYS and f"{column}_old" in both and pd.api.types.is_numeric_dtype(new[column])]
    gaps = pd.Series({column: float((both[column] - both[f"{column}_old"]).abs().max()) for column in columns})
    worst = gaps.sort_values(ascending=False).head(5)
    print(f"{label}: {len(new)} rows, {unmatched} without a match, {len(columns)} columns compared")
    print(worst.to_string(float_format="%.3e"))
    ratings = [column for column in ("rating_off", "rating_def", "rating_total", "prior_off", "prior_def",
                                     "box_adj_off", "box_adj_def") if column in gaps.index]
    print("   " + ", ".join(f"{column} {gaps[column]:.2e}" for column in ratings))
    return float("inf") if unmatched else float(gaps[ratings].max())


def main() -> int:
    step3 = pd.read_parquet("outputs/season_ratings_rd143_step3.parquet")
    rated = pd.read_parquet("outputs/season_ratings_pre147b_step3.parquet")
    first = gap(rated, step3[step3.season.isin(rated.season.unique())], "2015 at step 3, the repair against today's")
    final = gap(pd.read_parquet("outputs/season_ratings_pre147b_rd143.parquet"),
                pd.read_parquet("outputs/season_ratings_rd143.parquet"),
                "the incumbent's steps 4 and 5 again against its table")
    ok = first < SAME and final < SAME
    print("the comparison passes" if ok else f"the comparison FAILS: {first:.2e} at step 3, {final:.2e} in the table")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
