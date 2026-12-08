"""Beside 15 and 20: steals, blocks and height in one playoff fit.  1997-2026.

15 and 20 read each trait alone: a five with more steals defends better in the playoffs than its ratings say, a five
with more blocks or more height worse.  The three go together (a short player has more steals and fewer blocks), so
one of them could be standing in for another.  Here they share a fit, each with its own lean and its own playoff
difference:

  three            steals, blocks and height together
  steals, height   the two that separate a ball thief from a small player
  blocks, height   the two that separate a shot blocker from a tall player

each as 15 fits it ("playoffs") and as 20's last fit does ("playoffs own-team, time": each playoff team's own playoff
level on both ends, and playing time's own slope in the playoffs).

    .venv/Scripts/python scratch/2026-12-08_wing_defense/22_playoff_joint.py [--draws=100]

Writes outputs/wing_defense/playoff_joint_seasons.csv and playoff_joint_null.parquet.
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m15 = _load("settings_box_lean", "15_settings_box_lean.py")
m20 = _load("playoff_within_team", "20_playoff_within_team.py")

SETS = {"three": ("steals_per100", "blocks_per100", "height_in"),
        "steals, height": ("steals_per100", "height_in"),
        "blocks, height": ("blocks_per100", "height_in")}
ENDS = ("offense", "defense")


def models(teams: list) -> dict:
    levels = [f"po_{side}.{team}" for team in teams for side in ("def", "off")]
    out = {}
    for name, traits in SETS.items():
        base = [f"{t}|{end}" for t in traits for end in ENDS] \
            + [f"{t}.x.playoffs|{end}" for t in traits for end in ENDS] + ["playoffs.sum_off", "playoffs.sum_def"]
        out[f"playoffs::{name}"] = base
        out[f"playoffs own-team, time::{name}"] = base + levels + ["playoffs.time_off", "playoffs.time_def"]
    return out


def signed(fits, **extra) -> list:
    rows = []
    for (stage, run, model, column), value in fits.items():
        if "|" not in column:
            continue
        what, end = column.split("|")
        kind, together = model.split("::")
        value = -value if end == "defense" else value
        rows.append(dict(**extra, stage=stage, run=run, model=kind, together=together, trait=what.split(".x.")[0],
                         what="playoff difference" if ".x." in what else "lean", end=end, value=value,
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
        careers = lean.Careers(lean.career_tables(seasons, m15.TRAITS, False), m15.TRAITS)
        permutations = careers.permutations(args.draws, m15.SEED)
        for season in seasons:
            data = lean.load_season(season, m15.TRAITS)
            fixed = [dict(flags=m15.settings_of(f), sum_off=f.stints.rating_sum_off.to_numpy(float),
                          sum_def=f.stints.rating_sum_def.to_numpy(float)) for f in data.folds]
            teams = m20.playoff_teams(data.folds)
            own = m15.columns_from(lambda k, fold: fold.players[list(m15.TRAITS)].to_numpy(float), fixed)
            real += signed(data.fit(m20.with_teams(own, fixed, teams), models(teams)), season=season)
            players = np.unique(np.concatenate([f.ids for f in data.folds]))
            for draw, permutation in enumerate(permutations):
                donated = careers.donated(permutation, players, season)
                shuffled = m15.columns_from(lambda k, fold: donated.reindex(fold.ids).to_numpy(float), fixed)
                null += signed(data.fit(m20.with_teams(shuffled, fixed, teams), models(teams)), season=season,
                               draw=draw)
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    real, null = pd.DataFrame(real), pd.DataFrame(null)
    real.to_csv(wd.OUT / "playoff_joint_seasons.csv", index=False)
    null.to_parquet(wd.OUT / "playoff_joint_null.parquet", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    keys = ["stage", "run", "model", "together", "trait", "what", "end"]
    for label, lo, hi in m15.ERAS:
        part = real[(real.season >= lo) & (real.season <= hi)]
        shuffled = null[(null.season >= lo) & (null.season <= hi)] if len(null) else None
        if not len(part):
            continue
        table = lean.summarize(part, shuffled, keys).drop(columns="stage")
        table = table[(table.end == "defense") & (table.what == "playoff difference")]
        print(f"\n== {label}, defense, the playoff difference with the other traits in the same fit: positive means "
              "more under-rated in the playoffs")
        print(table.drop(columns=["end", "what"]).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
