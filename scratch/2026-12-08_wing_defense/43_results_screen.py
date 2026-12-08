"""Read-only: what his attackers do against him as inputs of Box Adj's line, scored on the within-season test
(registered in notes/DECISIONS.md, 2026-12-08 2:07 PM, with the addition of 2:18 PM).

This is 33_screen.py (experiment 143's direct screen on today's line, `rd143_line`) with other candidates: the
sixteen traits of 41_matchup_results.py, each from the fold's fit games alone and padded as the package pads its
matchup inputs, and assignment (the unpadded attackers_guarded_self_creation_per100 minus faced), the screen's result
of 12:50 PM, to stand beside them.  Every candidate gets a copy shuffled among the fold's players.  Matchup data
starts in 2018, so 2018-2026 are built; a season before has the candidates at 0 and its sums are the line's own.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/43_results_screen.py prepare
    .venv/Scripts/python scratch/2026-12-08_wing_defense/43_results_screen.py build
    .venv/Scripts/python scratch/2026-12-08_wing_defense/43_results_screen.py read

Go, by the registration: the within-season test's error on the rated seasons 2018-2026 falls beyond 2 standard errors,
in 7 or more of the 9 seasons, and beyond 2 against the shuffled copy.  A screen's number is for go or no-go, never
a promised size.  Writes outputs/direct/wing_defense_results/ and outputs/wing_defense/results_screen.csv.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wd  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m33 = _load("screen", "33_screen.py")
m41 = _load("matchup_results", "41_matchup_results.py")
TRAITS, PRIMARY = m41.TRAITS, m41.PRIMARY
FAMILIES = {"at the event": m41.EVENT, "by time": m41.BY_TIME}
m33.TAG = "wing_defense_results"
m33.CANDIDATES = [*TRAITS, "assignment"]


def candidate_values(season: int, repeat: int, fold: int) -> pd.DataFrame:
    """player_id -> the candidates of one fold, from its fit games."""
    role = pd.read_parquet(wd.OUT / "fold_traits" / f"{season}.parquet")
    role = role[(role.repeat == repeat) & (role.fold == fold)].set_index("player_id")
    faced = pd.read_parquet(wd.OUT / "faced" / f"{season}.parquet")
    faced = faced[(faced.repeat == repeat) & (faced.fold == fold)].set_index("player_id").faced
    traits = pd.read_parquet(m41.FOLDS / f"{season}.parquet")
    traits = traits[(traits.repeat == repeat) & (traits.fold == fold)].set_index("player_id")
    table = traits[list(TRAITS)].reindex(role.index)
    table["assignment"] = role[m33.CREATION + "_raw"] - faced.reindex(role.index)
    return table[m33.CANDIDATES]


m33.candidate_values = candidate_values


def read(args) -> int:
    pd.set_option("display.width", 280)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 80)
    s = m33.Screen()
    today = s.meta["today"]
    base = ["O:fitted", "D:fitted", *[f"O:{n}" for n in today], *[f"D:{n}" for n in today]]
    rated = m33.BUILT_SEASONS
    base_err = s.errors(base, rated)
    print(f"today's line: mean error {s.errors(base, m33.ALL_SEASONS).mean():.4f} over the 30 rated seasons, "
          f"{base_err.mean():.4f} over 2018-2026\n")
    short = {t: t.replace("matchup_", "").replace("_per100", "") for t in TRAITS}
    lists = {"assignment, defense": ["D:assignment"]}
    for trait in TRAITS:
        lists[f"{short[trait]}, defense"] = [f"D:{trait}"]
        lists[f"{short[trait]}, both ends"] = [f"D:{trait}", f"O:{trait}"]
    for trait in PRIMARY:
        lists[f"{short[trait]} and assignment, defense"] = [f"D:{trait}", "D:assignment"]
    for family, names in FAMILIES.items():
        three = [f"D:{t}" for t in names[:3]]
        lists[f"the three primaries {family}, defense"] = three
        lists[f"the three primaries {family} and assignment, defense"] = [*three, "D:assignment"]
        lists[f"all eight {family}, defense"] = [f"D:{t}" for t in names]
    lists["all sixteen, defense"] = [f"D:{t}" for t in TRAITS]
    rows, by_season = [], pd.DataFrame({"season": rated, "today": base_err})
    for label, names in lists.items():
        real = s.errors([*base, *names], rated) - base_err
        null = s.errors([*base, *[n.replace(":", ":shuffled_") for n in names]], rated) - base_err
        paired = real - null
        row = dict(added=label, **m33.summary(real), shuffled_change=null.mean(),
                   against_shuffled_z=paired.mean() / (paired.std(ddof=1) / np.sqrt(len(paired))))
        row["go"] = bool(row["z"] <= -2 and row["seasons_better"] >= 7 and row["against_shuffled_z"] <= -2)
        if len(names) == 1:
            row["weight"] = s.weight([*base, *names], names[0], rated)
        rows.append(row)
        by_season[label] = real
    table = pd.DataFrame(rows)
    table.to_csv(wd.OUT / "results_screen.csv", index=False)
    by_season.to_csv(wd.OUT / "results_screen_seasons.csv", index=False)
    print("Each list added to today's line, minus today's line, on the rated seasons 2018-2026; below 0 is better")
    print(table.round(4).to_string(index=False))
    shown = ["season", "today", "assignment, defense", *[c for c in by_season.columns if c.endswith(", defense")
                                                         and table.set_index("added").loc[c, "go"]]]
    print("\nby rated season, assignment and every list that is a go:")
    print(by_season[list(dict.fromkeys(shown))].round(4).to_string(index=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "build", "read"))
    parser.add_argument("--seasons", default="")
    args = parser.parse_args()
    return {"prepare": m33.prepare, "build": m33.build, "read": read}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
