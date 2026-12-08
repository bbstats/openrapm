"""Where the owner's 72 test cases stand in the assignment measures, and what the line over all players says about
them: the mean of their standardized trait times the line's lean, against their own held-back lean (19).

A trait is standardized in each fold as lean.py does it (players with 60 or more offensive possessions, weighted by
them) and averaged over the season's 12 folds.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/31_test_case_standing.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import use_utf8  # noqa: E402

CREATION = "attackers_guarded_self_creation_per100"
SHARE = "top_self_creator_guarded_share"
TRAITS = (CREATION, SHARE, "guarded", "faced", "assignment")


def season_standing(season: int) -> pd.DataFrame:
    matchup = lean.matchup_traits(season)
    faced = pd.read_parquet(wd.OUT / "faced" / f"{season}.parquet")
    parts = []
    for repeat in range(3):
        for fold in range(4):
            ids, poss, table = lean.fold_players(season, repeat, fold, (), matchup)
            mine = faced[(faced.repeat == repeat) & (faced.fold == fold)].set_index("player_id").faced
            table = table.assign(faced=mine.reindex(table.index).to_numpy(float), guarded=table[CREATION + "_raw"])
            table["assignment"] = table.guarded - table.faced
            z = lean.standardize(table[list(TRAITS)].to_numpy(float), poss)
            parts.append(pd.DataFrame(z, index=ids, columns=list(TRAITS)))
    return pd.concat(parts).groupby(level=0).mean().assign(season=season)


def main() -> int:
    use_utf8()
    pd.set_option("display.width", 220)
    cases = pd.read_csv(wd.OUT / "playoff_stoppers.csv")
    standing = pd.concat([season_standing(int(s)).reset_index(names="player_id") for s in sorted(cases.season.unique())])
    cases = cases.merge(standing, on=["season", "player_id"], how="left")
    verdicts = pd.read_csv(wd.OUT / "verdicts.csv")
    verdicts = verdicts[verdicts.table.str.startswith("read 1, the line over all players")].set_index("read")
    nine = pd.read_csv(wd.OUT / "floor_or_assignment_nine.csv")
    nine = nine[(nine.stage == "shipped") & (nine.end == "defense")].set_index(["run", "model", "trait"])["mean"]
    line = {CREATION: (verdicts.loc[CREATION, "lean_free"], verdicts.loc[CREATION, "lean_own"]),
            SHARE: (verdicts.loc[SHARE, "lean_free"], verdicts.loc[SHARE, "lean_own"]),
            "assignment": (nine[("width free", "assignment alone", "assignment")],
                           nine[("own width", "assignment alone", "assignment")])}
    rows = []
    for label, part in (("all 72 listed", cases), ("the wings among them", cases[cases.guards_small_or_middle == 1]),
                        ("the big men among them", cases[cases.guards_small_or_middle != 1])):
        row = {"who": label, "players": len(part)}
        for trait in TRAITS:
            row[f"mean standing, {trait}"] = part[trait].mean()
        for trait, (free, own) in line.items():
            row[f"the line says, {trait}, width free"] = part[trait].mean() * free
            row[f"the line says, {trait}, own width"] = part[trait].mean() * own
        rows.append(row)
    print(pd.DataFrame(rows).set_index("who").T.round(3).to_string())
    print("\nshare of the listed above the average player in each measure:")
    print((cases[list(TRAITS)] > 0).mean().round(2).to_string())
    print("\nshare of the listed in the top fifth of all shown players by standing (z above 0.84):")
    print((cases[list(TRAITS)] > 0.84).mean().round(2).to_string())
    cases[["season", "team", "player_name", "group", *TRAITS]].to_csv(wd.OUT / "test_case_standing.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
