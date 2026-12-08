"""Is the playoff difference about the playoffs, or about facing good offenses?

15 and 20 found that a five with more steals defends better in the playoffs than its ratings say and a taller five
worse.  Playoff opponents are the league's better offenses, so the same thing could hold on any night against a
strong five.  Here each trait's lean is free to differ with the strength of the five on the other end: for the
defending five's trait, the attacking five's summed offensive rating; for the attacking five's trait, the defending
five's summed defensive rating; each in standard deviations of the fold's held-back stints, positive for the stronger
five.  Three fits a trait:

  strong     the lean and its difference per standard deviation of the other five's strength
  playoffs   15's fit: the lean and its playoff difference
  both       the two differences in one fit: what is left of the playoff difference once strength is held

    .venv/Scripts/python scratch/2026-12-08_wing_defense/21_opponent_strength.py [--matchups] [--draws=100]

Without --matchups: steals, blocks and height, 1997-2026.  With it: the self-creation of the attackers guarded and
the top-creator share, 2018-2026 (the seasons with fold traits on disk).
Writes outputs/wing_defense/opponent_strength[_matchups]_seasons.csv and _null.parquet.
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

BOX = ("steals_per100", "blocks_per100", "height_in")
MATCHUP = ("attackers_guarded_self_creation_per100", "top_self_creator_guarded_share")
ERAS = (("all seasons", 1997, 2026), ("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
ENDS = ("offense", "defense")
SEED = 20261208


def standing(values: np.ndarray, w: np.ndarray) -> np.ndarray:
    centre = np.average(values, weights=w)
    return (values - centre) / np.sqrt(np.average((values - centre) ** 2, weights=w))


def columns_from(values_of_fold, traits: tuple):
    def columns(k, fold):
        z = lean.standardize(values_of_fold(k, fold), fold.poss)
        g = fold.stints
        playoffs = g.playoffs.to_numpy(float)
        so, sd = g.rating_sum_off.to_numpy(float), g.rating_sum_def.to_numpy(float)
        # the defense sum is points allowed, so the stronger defending five has the lower one
        other = {"defense": standing(so, fold.w), "offense": -standing(sd, fold.w)}
        out = {"playoffs.sum_off": playoffs * so, "playoffs.sum_def": playoffs * sd}
        for end, p in lean.ENDS:
            sums = lean.lineup_sum(z, fold.where[p])
            for j, trait in enumerate(traits):
                out[f"{trait}|{end}"] = sums[:, j]
                out[f"{trait}.x.strong|{end}"] = sums[:, j] * other[end]
                out[f"{trait}.x.playoffs|{end}"] = sums[:, j] * playoffs
        return out
    return columns


def models(traits: tuple) -> dict:
    out = {}
    for trait in traits:
        lean_, strong, playoffs = ([f"{trait}{part}|{end}" for end in ENDS] for part in ("", ".x.strong", ".x.playoffs"))
        sums = ["playoffs.sum_off", "playoffs.sum_def"]
        out[f"strong::{trait}"] = lean_ + strong
        out[f"playoffs::{trait}"] = lean_ + playoffs + sums
        out[f"both::{trait}"] = lean_ + strong + playoffs + sums
    return out


def signed(fits, **extra) -> list:
    rows = []
    for (stage, run, model, column), value in fits.items():
        if "|" not in column:
            continue
        what, end = column.split("|")
        kind, trait = model.split("::")
        value = -value if end == "defense" else value
        rows.append(dict(**extra, stage=stage, run=run, model=kind, trait=trait,
                         what=what.split(".x.")[1] if ".x." in what else "lean", end=end, value=value,
                         scaled=value * fits.scale[(stage, run, model, column)]))
    return rows


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--matchups", action="store_true")
    parser.add_argument("--first", type=int, default=None)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args(argv)
    traits = MATCHUP if args.matchups else BOX
    first = args.first or (2018 if args.matchups else 1997)
    seasons = [s for s in range(first, args.last + 1)
               if not args.matchups or (lean.FOLD_TRAITS / f"{s}.parquet").exists()]
    columns_read = () if args.matchups else traits
    started = time.time()
    real, null = [], []
    with one_thread():
        careers = lean.Careers(lean.career_tables(seasons, columns_read, args.matchups), traits)
        permutations = careers.permutations(args.draws, SEED)
        for season in seasons:
            data = lean.load_season(season, columns_read, with_matchups=args.matchups)
            own = columns_from(lambda k, fold: fold.players[list(traits)].to_numpy(float), traits)
            real += signed(data.fit(own, models(traits)), season=season)
            players = np.unique(np.concatenate([f.ids for f in data.folds]))
            for draw, permutation in enumerate(permutations):
                donated = careers.donated(permutation, players, season)
                shuffled = columns_from(lambda k, fold: donated.reindex(fold.ids).to_numpy(float), traits)
                null += signed(data.fit(shuffled, models(traits)), season=season, draw=draw)
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    real, null = pd.DataFrame(real), pd.DataFrame(null)
    name = "opponent_strength_matchups" if args.matchups else "opponent_strength"
    real.to_csv(wd.OUT / f"{name}_seasons.csv", index=False)
    null.to_parquet(wd.OUT / f"{name}_null.parquet", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    keys = ["stage", "run", "model", "trait", "what", "end"]
    for label, lo, hi in ERAS:
        part = real[(real.season >= lo) & (real.season <= hi)]
        if not len(part) or (args.matchups and label != "all seasons"):
            continue
        shuffled = null[(null.season >= lo) & (null.season <= hi)] if len(null) else None
        table = lean.summarize(part, shuffled, keys).drop(columns="stage")
        print(f"\n== {label}, defense: positive means the games say better than the ratings; 'strong' is the "
              "difference for each standard deviation of the attacking five's strength, 'playoffs' the difference on "
              "playoff stints")
        print(table[table.end == "defense"].drop(columns="end").round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
