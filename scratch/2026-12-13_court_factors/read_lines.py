"""Step 3's reading: the within-season test of Box Adj's line on the arena-corrected zone counts (court152_line) and
on the placebo (court152p_line), each against the incumbent's line (est151a_line), paired by season, by era.

For each rated season the weights are solved on the seasons more than one from it, each counted
second_prior.season_weight at a half-life of 8, the line's penalty 1e-4, as age_out_read.py does, and scored on the
rated season's own sums.  The three lines share their folds, targets and held-back stints, so their yy and sw must
agree; only the zone inputs differ.

    python scratch/2026-12-13_court_factors/read_lines.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm import rating_line
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
TAGS = {"incumbent": "est151a_line", "corrected": "court152_line", "placebo": "court152p_line"}
PENALTY, HALF_LIFE = 1e-4, 8.0
SEASONS = list(range(1997, 2027))
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all 30", 1997, 2026))
OUT = Path(__file__).resolve().parent / "out"


def load(tag: str) -> dict:
    directory = resolve(load_config(), "outputs") / "second_prior" / tag
    sums = {}
    for season in SEASONS:
        with np.load(directory / f"sums_{season}.npz") as d:
            sums[season] = rating_line.RatingSums(Q=d["Q"], c=d["c"], yy=float(d["yy"]), sw=float(d["sw"]))
    return sums


def errors(sums: dict) -> dict:
    out = {}
    every = np.arange(sums[SEASONS[0]].Q.shape[0])
    for rated in SEASONS:
        parts = [sums[s].scaled(0.5 ** (abs(s - rated) / HALF_LIFE)) for s in SEASONS if abs(s - rated) > 1]
        total = sum(parts[1:], parts[0])
        out[rated] = sums[rated].error(rating_line._solve(total, every, PENALTY))
    return out


def main() -> int:
    sums = {name: load(tag) for name, tag in TAGS.items()}
    for name in ("corrected", "placebo"):
        for s in SEASONS:
            a, b = sums["incumbent"][s], sums[name][s]
            assert abs(a.yy - b.yy) < 1e-6 * a.yy and a.sw == b.sw, (name, s)
    table = pd.DataFrame({name: errors(s) for name, s in sums.items()}).rename_axis("season").reset_index()
    rows = []
    for name in ("corrected", "placebo"):
        for era, first, last in ERAS:
            ch = (table[name] - table.incumbent)[(table.season >= first) & (table.season <= last)].to_numpy()
            se = ch.std(ddof=1) / np.sqrt(len(ch))
            rows.append(dict(line=name, era=era, change=round(ch.mean(), 4), standard_error=round(se, 4),
                             z=round(ch.mean() / se, 2), seasons_better=int((ch < 0).sum()), seasons=len(ch)))
    summary = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "lines_by_season.csv", index=False)
    summary.to_csv(OUT / "lines_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("within-season test, change against the incumbent's line; below 0 is better")
    print(summary.to_string(index=False))
    print("\nby season")
    print(table.assign(corrected_minus=table.corrected - table.incumbent, placebo_minus=table.placebo - table.incumbent)
          .round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
