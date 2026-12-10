"""Read-only: experiment 150's year-over-year test by direction and by era, as built and at matched width.

Check 63 scores each of 28 seasons from the ratings of the season before ("prev", the rating looking forward) and of
the season after ("next").  Experiment 142 failed in one direction only, so the two are read apart (registered in
notes/DECISIONS.md, "Experiment 150").  Prints the candidate's error less the incumbent's, below 0 better: the
team-game squared error and the stint squared error, with the standard error over scored seasons.

    .venv/Scripts/python -I scratch/2026-12-10_no_body/yoy150.py [BUILT MATCHED]

Reads outputs/yoy_<BUILT>.parquet and outputs/yoy_<MATCHED>.parquet (the chain's and the matched width's files).
"""
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
MEASURES = {"tg": "team-game", "mse": "stint"}
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all", 1997, 2026))


def main() -> None:
    built, matched = sys.argv[1:3] if len(sys.argv) == 3 else ("oncourt150", "matched150")
    rows = []
    for tag, label in ((built, "as built"), (matched, "matched width")):
        frame = pd.read_parquet(f"outputs/yoy_{tag}.parquet")
        frame = frame[(frame.split == "all") & (frame.group == "all")].copy()
        frame["train"] = frame.train.astype(int)
        frame[["name", "direction"]] = frame.system.str.split(":", expand=True)
        keys = ["held_out", "train", "direction"]
        mine = frame[frame.name == tag].set_index(keys)
        base = frame[frame.name == "incumbent"].set_index(keys)
        diff = (mine[list(MEASURES)] - base[list(MEASURES)]).reset_index()
        for direction in ("prev", "next", "both"):
            part = diff if direction == "both" else diff[diff.direction == direction]
            for era, first, last in ERAS:
                keep = part[(part.held_out >= first) & (part.held_out <= last)]
                for column, measure in MEASURES.items():
                    season = keep.groupby("held_out")[column].mean()
                    se = season.std(ddof=1) / np.sqrt(len(season)) if len(season) > 1 else np.nan
                    rows.append({"table": label, "direction": direction, "era": era, "error": measure,
                                 "mean change": season.mean(), "standard error": se,
                                 "in standard errors": season.mean() / se if se else np.nan,
                                 "seasons better": int((season < 0).sum()), "of": len(season)})
    print("the candidate's year-over-year error less the incumbent's; below 0 is better; prev is the rating of the "
          "season before predicting the scored season, next the season after")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
