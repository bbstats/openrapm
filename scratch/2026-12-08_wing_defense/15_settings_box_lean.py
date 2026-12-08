"""Beside Read 3: are steals, blocks and height worth less, or more, in the playoffs and late in close games than the
ratings say?  Every season 1997-2026 (these traits need no matchup data).

The claim says the game changes in those settings (slower, more isolations), so a defender whose rating rests on
steals and blocks should defend worse there than his rating says, and the lean of steals and blocks should turn
negative on those stints.  For each trait: its lean on all held-back stints, and how much the lean differs on
playoff stints and on stints that start in the last five minutes of the fourth quarter or overtime with the margin
within 5 (lean.py; positive: the games say those players are better than their ratings; a positive difference: more
under-rated in the setting).

    .venv/Scripts/python scratch/2026-12-08_wing_defense/15_settings_box_lean.py [--draws=100]

Writes outputs/wing_defense/settings_box_lean_seasons.csv and settings_box_lean_null.parquet.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

ERAS = (("all seasons", 1997, 2026), ("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
TRAITS = ("steals_per100", "blocks_per100", "height_in", "def_rebounds_per100", "fouls_per100")
SETTINGS = ("playoffs", "late")
SEED = 20261208


def settings_of(fold) -> dict:
    g = fold.stints
    late = ((g.period >= 4) & (g.start_clock <= 300) & (g.margin_h.abs() <= 5)).to_numpy(float)
    return {"playoffs": g.playoffs.to_numpy(float), "late": late}


def columns_from(values_of_fold, fixed: list):
    def columns(k, fold):
        z = lean.standardize(values_of_fold(k, fold), fold.poss)
        keep = fixed[k]
        out = {}
        for end, p in lean.ENDS:
            sums = lean.lineup_sum(z, fold.where[p])
            for j, trait in enumerate(TRAITS):
                out[f"{trait}|{end}"] = sums[:, j]
                for setting in SETTINGS:
                    out[f"{trait}.x.{setting}|{end}"] = sums[:, j] * keep["flags"][setting]
        for setting in SETTINGS:
            flag = keep["flags"][setting]
            out[f"{setting}.flag"] = flag
            out[f"{setting}.sum_off"], out[f"{setting}.sum_def"] = flag * keep["sum_off"], flag * keep["sum_def"]
        return out
    return columns


def models() -> dict:
    out = {}
    ends = ("offense", "defense")
    for trait in TRAITS:
        out[f"everyone::{trait}"] = [f"{trait}|{end}" for end in ends]
        for setting in SETTINGS:
            extra = [f"{setting}.sum_off", f"{setting}.sum_def"] + ([] if setting == "playoffs" else [f"{setting}.flag"])
            out[f"{setting}::{trait}"] = [f"{trait}|{end}" for end in ends] \
                + [f"{trait}.x.{setting}|{end}" for end in ends] + extra
    return out


def signed(fits: dict, **extra) -> list:
    rows = []
    for (stage, run, model, column), value in fits.items():
        if "|" not in column:
            continue
        what, end = column.split("|")
        kind, trait = model.split("::")
        value = -value if end == "defense" else value
        rows.append(dict(**extra, stage=stage, run=run, model=kind, trait=trait,
                         what="difference in the setting" if ".x." in what else "lean", end=end, value=value,
                         scaled=value * fits.scale[(stage, run, model, column)]))
    return rows


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--first", type=int, default=1997)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args(argv)
    seasons = range(args.first, args.last + 1)
    started = time.time()
    real, null, counts = [], [], []
    with one_thread():
        careers = lean.Careers(lean.career_tables(seasons, TRAITS, False), TRAITS)
        permutations = careers.permutations(args.draws, SEED)
        print(f"careers of {len(careers.players):,} players ({time.time() - started:.0f}s)", flush=True)
        for season in seasons:
            data = lean.load_season(season, TRAITS)
            fixed = [dict(flags=settings_of(f), sum_off=f.stints.rating_sum_off.to_numpy(float),
                          sum_def=f.stints.rating_sum_def.to_numpy(float)) for f in data.folds]
            total = sum(f.w.sum() for f in data.folds)
            counts.append(dict(season=season, **{s: sum((f.w * k["flags"][s]).sum() for f, k in zip(data.folds, fixed))
                                                 / total for s in SETTINGS}))
            own = columns_from(lambda k, fold: fold.players[list(TRAITS)].to_numpy(float), fixed)
            real += signed(data.fit(own, models()), season=season)
            players = np.unique(np.concatenate([f.ids for f in data.folds]))
            for draw, permutation in enumerate(permutations):
                donated = careers.donated(permutation, players, season)
                shuffled = columns_from(lambda k, fold: donated.reindex(fold.ids).to_numpy(float), fixed)
                null += signed(data.fit(shuffled, models()), season=season, draw=draw)
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    real, null, counts = pd.DataFrame(real), pd.DataFrame(null), pd.DataFrame(counts)
    real.to_csv(wd.OUT / "settings_box_lean_seasons.csv", index=False)
    null.to_parquet(wd.OUT / "settings_box_lean_null.parquet", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(f"share of held-back possessions: playoffs {counts.playoffs.mean():.3f}, late and close {counts.late.mean():.3f}")
    keys = ["stage", "run", "model", "trait", "what", "end"]
    for label, lo, hi in ERAS:
        part = real[(real.season >= lo) & (real.season <= hi)]
        shuffled = null[(null.season >= lo) & (null.season <= hi)]
        if not len(part):
            continue
        table = lean.summarize(part, shuffled, keys).drop(columns="stage")
        print(f"\n== {label}, defense: positive means the games say he is better than his rating")
        print(table[table.end == "defense"].drop(columns="end").round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
