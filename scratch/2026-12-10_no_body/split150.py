"""Read-only: experiment 150's cost split between the box-score prior and Box Adj (notes/DECISIONS.md, "Experiment
150", reading 2).

Box Adj's part from the lines' saved sums, outputs/second_prior/<tag>/sums_<season>.npz.  Each rated season's line is
solved as the test setting solves it (second_prior.season_coefficients: the seasons more than one from it, each
counted 0.5 ** (distance / 8), the matchup columns the season lacks left out) and scored on the season's own sums
(rating_line.RatingSums.error), in four cells:

    A_full   today's line on today's box-score prior: wing149_line's sums, every column
    A_less   the same sums with height_in and weight_lb left out on both ends
    B_full   the shipped list on the box-score prior without the two: oncourt150_line_body's sums, every column
    B_less   the list without them on that prior: oncourt150_line's sums

B_less must equal B_full's sums with the four columns left out, since the new list's sums are a block of the shipped
list's: printed as a check.  The split depends on which part comes out first, so both orders:

    prior first     the prior B_full - A_full, then Box Adj B_less - B_full
    Box Adj first   Box Adj A_less - A_full, then the prior B_less - A_less

The total is B_less - A_full either way.  Paired by season and read by era.  Writes outputs/csv/split150_seasons.csv
and outputs/csv/split150.csv.

    .venv/Scripts/python scratch/2026-12-10_no_body/split150.py [--today wing149_line] [--body oncourt150_line_body]
        [--new oncourt150_line]
With --new "" the cell B_less is B_full's sums less the four columns; with --body "" only the A cells are read.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve
from openrapm.data.second_prior_files import load_grams
from openrapm.features import LISTED_BODY
from openrapm.settings import TEST

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
SHIPPED = "context_types_no_age_team_zones_defence_only_matchups_centred"
NEW = "context_types_no_age_no_body_team_zones_defence_only_matchups_centred"
SEASONS = list(range(1997, 2027))
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all 30", 1997, 2026))
PRIOR = TEST.prior


def body_columns(input_set: str) -> list:
    """Both ends' columns of height_in and weight_lb in the sums of `input_set`."""
    names = list(second_prior.INPUT_SETS[input_set])
    out = []
    for name in LISTED_BODY:
        offence = rating_line.FITTED_PARTS + names.index(name)
        out += [offence, offence + len(names)]
    return out


def line_error(grams: dict, season: int, input_set: str, extra_left=()) -> float:
    """The rated season's line as the test setting fits it, scored on the season's own sums."""
    train = second_prior._line_seasons(grams, season, set(SEASONS), TEST.exclude_neighbours,
                                       PRIOR.second_prior_nearest)
    left = sorted(set(second_prior.missing_columns(grams, season, input_set)) | set(extra_left))
    parts = second_prior._line_parts(grams, season, train, PRIOR.second_prior_halflife)
    return grams[season].error(rating_line.every_weight(parts, PRIOR.second_prior_penalty, left))


def by_era(table: pd.DataFrame, label: str, column: str, against: str) -> list:
    rows = []
    for era, first, last in ERAS:
        inside = table[(table.season >= first) & (table.season <= last)]
        change = (inside[column] - inside[against]).to_numpy()
        error = change.std(ddof=1) / np.sqrt(len(change))
        rows.append(dict(reading=label, era=era, change=round(float(change.mean()), 4),
                         standard_error=round(float(error), 4), seasons_worse=int((change > 0).sum()),
                         seasons=len(change)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--today", default="wing149_line")
    parser.add_argument("--body", default="oncourt150_line_body")
    parser.add_argument("--new", default="oncourt150_line")
    args = parser.parse_args()
    cfg = load_config()
    print(f"the test setting's line: neighbours left out {TEST.exclude_neighbours}, half-life "
          f"{PRIOR.second_prior_halflife:g}, penalty {PRIOR.second_prior_penalty:g}, nearest "
          f"{PRIOR.second_prior_nearest}", flush=True)
    today = load_grams(cfg, args.today)
    body = body_columns(SHIPPED)
    rows = [dict(season=season, A_full=line_error(today, season, SHIPPED),
                 A_less=line_error(today, season, SHIPPED, body)) for season in SEASONS]
    table = pd.DataFrame(rows)
    if args.body:
        shipped = load_grams(cfg, args.body)
        table["B_full"] = [line_error(shipped, season, SHIPPED) for season in SEASONS]
        table["B_full_less"] = [line_error(shipped, season, SHIPPED, body) for season in SEASONS]
        if args.new:
            new = load_grams(cfg, args.new)
            table["B_less"] = [line_error(new, season, NEW) for season in SEASONS]
            gap = (table.B_less - table.B_full_less).abs().max()
            print(f"check: {args.new} against {args.body} less the four columns, largest gap {gap:.2e}"
                  f"{'' if gap < 1e-6 else '  NOT THE SAME'}")
        else:
            table["B_less"] = table.B_full_less
    out = resolve(cfg, "outputs") / "csv"
    table.to_csv(out / "split150_seasons.csv", index=False)
    readings = by_era(table, "Box Adj on today's prior: A_less - A_full", "A_less", "A_full")
    if "B_less" in table:
        readings += by_era(table, "total: B_less - A_full", "B_less", "A_full")
        readings += by_era(table, "prior first, the prior: B_full - A_full", "B_full", "A_full")
        readings += by_era(table, "prior first, then Box Adj: B_less - B_full", "B_less", "B_full")
        readings += by_era(table, "Box Adj first, then the prior: B_less - A_less", "B_less", "A_less")
    summary = pd.DataFrame(readings)
    summary.to_csv(out / "split150.csv", index=False)
    print("each reading's change on the within-season test's error, paired by season; above 0 is worse")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
