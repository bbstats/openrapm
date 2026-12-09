"""Read-only: experiment 147's year-over-year test split by whether the ratings that predict come from a season with
matchup box scores.  The two inputs are 0 before 2018, so of check 63's 56 readings (28 scored seasons, the season
before and the season after predicting each) only the 16 whose predicting ratings are of 2018 or later can move by more
than the line's other weights do.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/yoy147.py [wing147b matched147b]

Reads outputs/yoy_wing147.parquet (as built) and outputs/yoy_matched147.parquet (each side's width matched to the
incumbent's); prints the candidate's error less the incumbent's, paired by reading: the team-game squared error, the
stint squared error, and the stint error with each side rescaled to the scored season.  Below 0 is better.
"""
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
MEASURES = {"tg": "team-game", "mse": "stint", "calib_side": "stint, each side rescaled"}


def main() -> None:
    rows, by_season = [], []
    built, matched = sys.argv[1:3] if len(sys.argv) == 3 else ("wing147", "matched147")
    for tag, label in ((built, "as built"), (matched, "matched width")):
        frame = pd.read_parquet(f"outputs/yoy_{tag}.parquet")
        frame = frame[(frame.split == "all") & (frame.group == "all")].copy()
        frame["train"] = frame.train.astype(int)            # the file keeps the predicting season as text
        frame[["name", "direction"]] = frame.system.str.split(":", expand=True)
        keys = ["held_out", "train", "direction"]
        mine = frame[frame.name == tag].set_index(keys)
        base = frame[frame.name == "incumbent"].set_index(keys)
        diff = (mine[list(MEASURES)] - base[list(MEASURES)]).reset_index()
        for part, keep in (("predicting ratings of 2018 on", diff.train >= 2018),
                           ("predicting ratings before 2018", diff.train < 2018), ("all", diff.train > 0)):
            for column, measure in MEASURES.items():
                values = diff.loc[keep, column]
                # two readings of one scored season share its games: the standard error over scored seasons
                season = diff[keep].groupby("held_out")[column].mean()
                rows.append({"table": label, "readings": part, "error": measure, "mean change": values.mean(),
                             "standard error": season.std(ddof=1) / np.sqrt(len(season)),
                             "in standard errors": season.mean() / (season.std(ddof=1) / np.sqrt(len(season))),
                             "readings better": int((values < 0).sum()), "of": len(values)})
        late = diff[diff.train >= 2018].assign(table=label)
        by_season.append(late)
    print("the candidate's year-over-year error less the incumbent's; below 0 is better")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    late = pd.concat(by_season)
    print("\nthe 16 readings whose predicting ratings are of 2018 on, team-game squared error")
    print(late.pivot_table(index=["held_out", "direction"], columns="table", values="tg").round(4).to_string())


if __name__ == "__main__":
    main()
