"""Read-only: is anything but Box Adj different between experiment 147's build and the incumbent's of 2026-11-19?

The incumbent's tables and folds (`rd143`) were built three weeks before the candidate's (`wing147`).  The two builds
should differ in Box Adj alone.  The box-score prior does not read Box Adj, so in every fold of the within-season test
each player's box-score prior (the fold's players file, prior_raw_off and prior_raw_def) must be the same in the two
builds; a gap means the panel, the features or the boosters moved in between, and the readings then compare more than
the two inputs.  The folds must also hold the same games back.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/drift147.py [--candidate wing147] [--incumbent rd143]

Prints the largest gap by era and the players whose rows are in one build only; exits 1 on a gap above 1e-6 or a
fold whose held-back games differ.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm.commands.second_prior import fold_players

sys.stdout.reconfigure(encoding="utf-8")
WITHIN = Path("outputs/within")
ERAS = (("1997-2006", 1997, 2006, "early"), ("2007-2016", 2007, 2016, "early"), ("2017-2026", 2017, 2026, "within"))
TOLERANCE = 1e-6


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--candidate", default="wing147")
    parser.add_argument("--incumbent", default="rd143")
    args = parser.parse_args()
    failed = False
    for label, first, last, folder in ERAS:
        mine, theirs = WITHIN / f"{args.candidate}_{folder}", WITHIN / f"{args.incumbent}_{folder}"
        worst, one_side, folds, same_games = 0.0, 0, 0, True
        for season in range(first, last + 1):
            a, b = pd.read_parquet(mine / f"folds_{season}.parquet"), pd.read_parquet(theirs / f"folds_{season}.parquet")
            same_games &= a.sort_index().equals(b.sort_index())
            for path in sorted(mine.glob(f"players_{season}_r*_f*.parquet")):
                stem = path.stem.removeprefix("players_")
                keys = ["player_id", "side"]
                left = fold_players(mine, stem)[[*keys, "prior_raw_off", "prior_raw_def"]]
                right = fold_players(theirs, stem)[[*keys, "prior_raw_off", "prior_raw_def"]]
                both = left.merge(right, on=keys, how="outer", suffixes=("_mine", "_theirs"), indicator=True)
                one_side += int((both["_merge"] != "both").sum())
                for column in ("prior_raw_off", "prior_raw_def"):
                    gap = (both[f"{column}_mine"] - both[f"{column}_theirs"]).abs()
                    worst = max(worst, float(np.nanmax(gap.to_numpy(float))) if gap.notna().any() else 0.0)
                folds += 1
        bad = worst > TOLERANCE or one_side > 0 or not same_games
        failed |= bad
        print(f"{label}: {folds} folds, the box-score prior's largest gap {worst:.1e}, rows in one build only "
              f"{one_side}, the same games held back: {same_games}{'  <-- DIFFERS' if bad else ''}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
