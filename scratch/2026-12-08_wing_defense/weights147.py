"""Read-only: what experiment 147's line, `wing147_line`, weighs on the defense end against today's, `rd143_line`
(notes/DECISIONS.md, "Experiment 143, the full build: result", has the mistake this guards against: an input's effect
described before its built weights were read).

1. The two new inputs' weights for every rated season 2018-2026, raw sign: the line predicts points allowed per 100, so
   a weight below 0 lowers points allowed and raises a defense rating.  Beside each, the weight times the spread of the
   input among that season's defenders (the square root of the column's mean square in the line's own sums), which is
   the move of one typical step of the input.
2. For one rated season (default 2026): every defense-end input whose weight moves, today's line against the new one,
   in the same units, the largest moves first.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/weights147.py [--season 2026]
"""
import argparse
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
F = rating_line.FITTED_PARTS
HALF_LIFE, PENALTY = 8.0, 1e-4


def load(directory, season):
    with np.load(directory / f"sums_{season}.npz") as data:
        return rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))


def solved(sums: dict, rated: int):
    """(weights, each column's root mean square in the summed normal equations) for the line of season `rated`."""
    parts = [sums[s].scaled(second_prior.season_weight(s, rated, HALF_LIFE)) for s in SEASONS if abs(s - rated) > 1]
    total = sum(parts[1:], parts[0])
    return (rating_line._solve(total, np.arange(total.Q.shape[0]), PENALTY),
            np.sqrt(np.clip(np.diag(total.Q) / total.sw, 0.0, None)))


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--season", type=int, default=2026)
    args = parser.parse_args()
    out = resolve(load_config(), "outputs")
    names, today_names = second_prior.INPUT_SETS[LIST], second_prior.INPUT_SETS[TODAY]
    k, k_today = len(names), len(today_names)
    line = {s: load(out / "second_prior" / "wing147_line", s) for s in SEASONS}
    today = {s: load(out / "second_prior" / "rd143_line", s) for s in SEASONS}
    rows = []
    for rated in range(2018, 2027):
        weights, spread = solved(line, rated)
        record = {"rated season": rated}
        for name in second_prior.MATCHUP_DEFENCE:
            at = F + k + names.index(name)
            record[f"{name} weight"] = weights[at]
            record[f"{name} one step"] = weights[at] * spread[at]
        rows.append(record)
    print("the two new inputs on the defense end, by rated season; below 0 lowers points allowed")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    new_w, new_spread = solved(line, args.season)
    old_w, old_spread = solved(today, args.season)
    table = []
    for name in names:
        at = F + k + names.index(name)
        before = old_w[F + k_today + today_names.index(name)] if name in today_names else np.nan
        table.append({"defense-end input": name, "today": before, "new": new_w[at],
                      "today, one step": before * new_spread[at], "new, one step": new_w[at] * new_spread[at]})
    frame = pd.DataFrame(table)
    frame["move, one step"] = frame["new, one step"] - frame["today, one step"].fillna(0.0)
    print(f"\n{args.season}'s line, defense end: the 15 inputs whose weight moves most, in points allowed per typical "
          f"step of the input")
    print(frame.reindex(frame["move, one step"].abs().sort_values(ascending=False).index).head(15).round(4)
          .to_string(index=False))
    fitted_new, fitted_old = new_w[:F], old_w[:F]
    print(f"\nthe fitted parts' weights, offense then defense: today {np.round(fitted_old, 4)}, new "
          f"{np.round(fitted_new, 4)}")
    offence_move = np.abs(new_w[F:F + k][[names.index(n) for n in today_names]] - old_w[F:F + k_today])
    print(f"the offense end's largest weight move, raw units: {offence_move.max():.5f} on "
          f"{today_names[int(offence_move.argmax())]}")


if __name__ == "__main__":
    main()
