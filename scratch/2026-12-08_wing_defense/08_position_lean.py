"""Read 6, position: do the held-back games say tall players, or short ones, are better or worse defenders than their
ratings?  Every season 1997-2026, by a player's own height (the fold files hold it for every season).

Two readings, each in both width runs and on both stages (the shipped rating, and its prior part alone):
  the line     the lean of height in standard deviations (lean.py)
  the thirds   the fold's players split into thirds of offensive possessions by height (ties by weight); the lean of
               each shortest-third and each tallest-third player on the floor against a middle-third player, in
               points per 100 for one player

Positive: the games say he is better than his rating.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/08_position_lean.py [--draws=100]

Writes outputs/wing_defense/position_lean_seasons.csv and position_lean_null.parquet.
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
TRAITS = ("height_in",)
MODELS = {"the line": ["z|offense", "z|defense"],
          "the thirds": ["short|offense", "short|defense", "tall|offense", "tall|defense"]}
SEED = 20261208


def thirds(values: np.ndarray, poss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(shortest third, tallest third) flags by possession-weighted thirds of `values`; a missing value is in
    neither."""
    ok = np.isfinite(values) & (poss > 0)
    order = np.argsort(values[ok], kind="stable")
    share = np.cumsum(poss[ok][order]) / poss[ok].sum()
    short, tall = np.zeros(len(values)), np.zeros(len(values))
    index = np.flatnonzero(ok)[order]
    short[index[share <= 1 / 3]] = 1.0
    tall[index[share > 2 / 3]] = 1.0
    return short, tall


def columns_from(values_of_fold):
    def columns(k, fold):
        height = values_of_fold(k, fold)
        z = lean.standardize(height[:, None], fold.poss)
        short, tall = thirds(height, fold.poss)
        traits = np.column_stack([z[:, 0], short, tall])
        out = {}
        for end, p in lean.ENDS:
            sums = lean.lineup_sum(traits, fold.where[p])
            out.update({f"z|{end}": sums[:, 0], f"short|{end}": sums[:, 1], f"tall|{end}": sums[:, 2]})
        return out
    return columns


def signed(fits: dict, **extra) -> list:
    rows = []
    for (stage, run, model, column), value in fits.items():
        what, end = column.split("|")
        value = -value if end == "defense" else value
        rows.append(dict(**extra, stage=stage, run=run, model=model, what=what, end=end, value=value,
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
    real, null = [], []
    with one_thread():
        careers = lean.Careers(lean.career_tables(seasons, (*TRAITS, "weight_lb"), False), TRAITS)
        permutations = careers.permutations(args.draws, SEED)
        print(f"careers of {len(careers.players):,} players ({time.time() - started:.0f}s)", flush=True)
        for season in seasons:
            data = lean.load_season(season, (*TRAITS, "weight_lb"))
            own = columns_from(lambda k, fold: fold.players.height_in.to_numpy(float)
                               + 1e-6 * fold.players.weight_lb.fillna(0).to_numpy(float))
            real += signed(data.fit(own, MODELS, stages=tuple(lean.STAGES)), season=season)
            players = np.unique(np.concatenate([f.ids for f in data.folds]))
            for draw, permutation in enumerate(permutations):
                donated = careers.donated(permutation, players, season).height_in
                shuffled = columns_from(lambda k, fold: donated.reindex(fold.ids).to_numpy(float))
                null += signed(data.fit(shuffled, MODELS, stages=("shipped",)), season=season, draw=draw)
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    real, null = pd.DataFrame(real), pd.DataFrame(null)
    real.to_csv(wd.OUT / "position_lean_seasons.csv", index=False)
    null.to_parquet(wd.OUT / "position_lean_null.parquet", index=False)
    pd.set_option("display.width", 250)
    keys = ["stage", "run", "model", "what", "end"]
    for label, lo, hi in ERAS:
        part = real[(real.season >= lo) & (real.season <= hi)]
        shuffled = null[(null.season >= lo) & (null.season <= hi)] if len(null) else None
        if not len(part):
            continue
        table = lean.summarize(part, shuffled, keys)
        print(f"\n== {label}: positive means the games say he is better than his rating")
        print(table[table.end == "defense"].round(3).to_string(index=False))
        if label == "all seasons":
            print("offense:")
            print(table[table.end == "offense"].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
