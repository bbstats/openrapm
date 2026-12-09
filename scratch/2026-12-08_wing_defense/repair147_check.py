"""Experiment 147's repair, checked on the stored sums before any build (the owner, 2026-12-08: "Both inputs, pre-2018
untouched"): with `second_prior.missing_columns` a rated season that does not have the two matchup inputs is solved
without them.

For every rated season 1997-2026, in the test setting (the seasons more than one away, half-life 8) and the product
setting (every other season), on `wing147_line`'s sums:

1. which columns the season's solve leaves out: both ends' two matchup columns before 2018, none from 2018 on;
2. the largest gap of its line to today's line, `rd143_line` on today's list: 0 before 2018, up to the sums' rounding;
3. the largest gap to the line of the first build, the solve with nothing left out: exactly 0 from 2018 on;
4. the same two gaps for the Box score column's weights (`season_first_stage`).

    .venv/Scripts/python scratch/2026-12-08_wing_defense/repair147_check.py

Exits 1 when a season before 2018 is further than 1e-9 from today's line or a season from 2018 on is not the first
build's line exactly.
"""
import sys

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
SEASONS = list(range(1997, 2027))
LIST = "context_types_no_age_team_zones_defence_only_matchups_centred"
TODAY = "context_types_no_age_team_zones_defence_only_centred"
HALF_LIFE, PENALTY, FOLDS = 8.0, 1e-4, 5
TOLERANCE = 1e-9


def load(directory, season):
    with np.load(directory / f"sums_{season}.npz") as data:
        return rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))


def gap(line: dict, other: dict, shared: list) -> float:
    """The largest absolute gap between two lines on the inputs both have, either end."""
    return max(float(np.abs(line[side][:, shared] - other[side][:, :len(shared)]).max()) for side in ("O", "D"))


def main() -> int:
    out = resolve(load_config(), "outputs")
    names, today_names = list(second_prior.INPUT_SETS[LIST]), list(second_prior.INPUT_SETS[TODAY])
    shared = [names.index(name) for name in today_names]
    new_only = [names.index(name) for name in second_prior.MATCHUP_DEFENCE]
    assert shared == list(range(len(today_names))), "today's inputs are the new list's first"
    new = {s: load(out / "second_prior" / "wing147_line", s) for s in SEASONS}
    today = {s: load(out / "second_prior" / "rd143_line", s) for s in SEASONS}
    trainable, rows, bad = set(SEASONS), [], []
    for near, setting in ((1, "test"), (0, "product")):
        for rated in SEASONS:
            args = (rated, trainable, near, FOLDS, PENALTY, 0, HALF_LIFE)
            left = second_prior.missing_columns(new, rated, LIST)
            repaired = second_prior.season_coefficients(new, *args, LIST)
            first_build = second_prior.season_coefficients(new, *args)
            todays = second_prior.season_coefficients(today, *args, TODAY)
            stage = (rated, trainable, near, FOLDS, PENALTY, 0)
            first = second_prior.season_first_stage(new, *stage, LIST, HALF_LIFE)
            first_today = second_prior.season_first_stage(today, *stage, TODAY, HALF_LIFE)
            record = {"setting": setting, "rated season": rated, "columns left out": len(left),
                      "largest weight on the two": max(float(np.abs(repaired[side][:, new_only]).max())
                                                       for side in ("O", "D")),
                      "gap to today's line": gap(repaired, todays, shared),
                      "gap to the first build's line": max(float(np.abs(repaired[side] - first_build[side]).max())
                                                           for side in ("O", "D")),
                      "Box score column, gap to today's": gap(first, first_today, shared)}
            rows.append(record)
            if rated < 2018 and (len(left) != 4 or record["gap to today's line"] > TOLERANCE
                                 or record["Box score column, gap to today's"] > TOLERANCE
                                 or record["largest weight on the two"] != 0.0):
                bad.append(record)
            if rated >= 2018 and (left or record["gap to the first build's line"] != 0.0):
                bad.append(record)
    frame = pd.DataFrame(rows)
    print(frame[frame.setting == "test"].drop(columns="setting").to_string(index=False, float_format="%.3g"))
    for setting, part in frame.groupby("setting"):
        early, late = part[part["rated season"] < 2018], part[part["rated season"] >= 2018]
        print(f"\n{setting} setting: 1997-2017 largest gap to today's line {early['gap to today\'s line'].max():.3g}, "
              f"Box score column {early['Box score column, gap to today\'s'].max():.3g}; 2018-2026 largest gap to the "
              f"first build's line {late['gap to the first build\'s line'].max():.3g}, and to today's line "
              f"{late['gap to today\'s line'].min():.3g} to {late['gap to today\'s line'].max():.3g}")
    print("\nPASS" if not bad else f"\nFAIL: {len(bad)} season lines are not as the repair says")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
