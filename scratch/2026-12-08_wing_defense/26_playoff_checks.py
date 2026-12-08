"""Three attacks on the playoff result of 15, 20 and 22 (steals worth more than rated in the playoffs, blocks and
height less).  1997-2026, no shuffled copies: the mean over the seasons and its season-to-season standard error.

  all rows           22's own fit again, to show this script gives 22's numbers
  no garbage time    the held-back stints the pipeline flags as garbage time dropped before the fit
  margin under 15    every stint that starts 15 or more points apart dropped
  placebo            regular-season stints only, and in place of the playoffs the stints where both teams are playoff
                     teams of that season: if "playoff difference" shows there too, the result is about good teams
                     meeting and not about the playoffs

Each with steals, blocks and height alone and together, as 15 fits a setting and inside each playoff team with playing
time's own slope in the setting (20's last fit).  The contrast is the three-way fit's steals difference minus its
blocks and height differences, season by season.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/26_playoff_checks.py

Writes outputs/wing_defense/playoff_checks_seasons.csv.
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
m22 = _load("playoff_joint", "22_playoff_joint.py")

SETS = {"three": ("steals_per100", "blocks_per100", "height_in"), "steals alone": ("steals_per100",),
        "blocks alone": ("blocks_per100",), "height alone": ("height_in",)}
ENDS = ("offense", "defense")
ROWS = {"all rows": lambda g: np.ones(len(g), dtype=bool),
        "no garbage time": lambda g: (g.is_gt == 0).to_numpy(),
        "margin under 15": lambda g: (g.margin.abs() < 15).to_numpy(),
        "placebo": lambda g: (g.playoffs == 0).to_numpy()}


def season_of(season: int, stints: pd.DataFrame) -> lean.Season:
    """lean.load_season on the rows given: the weights and the team levels are those of the kept rows."""
    m154 = lean.checks()
    folds = []
    for (repeat, fold), group in stints.groupby(["repeat", "fold"], sort=True):
        group = group.reset_index(drop=True)
        w = group.w.to_numpy(float)
        ids, poss, table = lean.fold_players(season, int(repeat), int(fold), m15.TRAITS, None)
        index = pd.Index(ids)
        where = {p: index.get_indexer(group[lean.SLOTS[p]].to_numpy(np.int64).ravel()).reshape(-1, 5)
                 for _, p in lean.ENDS}
        folds.append(lean.Fold(season, int(repeat), int(fold), w, m154.projector(m154.team_levels(group), w), where,
                               ids, poss, table, group))
    return lean.Season(season, folds)


def models(teams: list, level: bool) -> dict:
    """22's two fits for each set; `level` adds the setting's own level to the first (the playoffs have theirs among
    the fold's team levels, the placebo does not)."""
    levels = [f"po_{side}.{team}" for team in teams for side in ("def", "off")]
    out = {}
    for name, traits in SETS.items():
        base = [f"{t}|{end}" for t in traits for end in ENDS] \
            + [f"{t}.x.playoffs|{end}" for t in traits for end in ENDS] + ["playoffs.sum_off", "playoffs.sum_def"]
        out[f"playoffs::{name}"] = base + (["playoffs.flag"] if level else [])
        out[f"playoffs own-team, time::{name}"] = base + levels + ["playoffs.time_off", "playoffs.time_def"]
    return out


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--first", type=int, default=1997)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args(argv)
    started = time.time()
    real, shares = [], []
    with one_thread():
        for season in range(args.first, args.last + 1):
            stints = pd.read_parquet(lean.STINTS / f"stints_{season}.parquet")
            in_playoffs = stints[stints.playoffs == 1]
            teams = sorted(set(in_playoffs.team_def) | set(in_playoffs.team_off))
            for name, keep in ROWS.items():
                data = season_of(season, stints[keep(stints)])
                fixed = []
                for f in data.folds:
                    flags = m15.settings_of(f)
                    if name == "placebo":
                        g = f.stints
                        flags["playoffs"] = (g.team_off.isin(teams) & g.team_def.isin(teams)).to_numpy(float)
                    fixed.append(dict(flags=flags, sum_off=f.stints.rating_sum_off.to_numpy(float),
                                      sum_def=f.stints.rating_sum_def.to_numpy(float)))
                total = sum(f.w.sum() for f in data.folds)
                shares.append(dict(season=season, rows=name, possessions=total / 3,
                                   in_setting=sum((f.w * k["flags"]["playoffs"]).sum()
                                                  for f, k in zip(data.folds, fixed)) / total))
                own = m15.columns_from(lambda k, fold: fold.players[list(m15.TRAITS)].to_numpy(float), fixed)
                fits = data.fit(m20.with_teams(own, fixed, teams), models(teams, name == "placebo"),
                                runs=("width free",))
                real += m22.signed(fits, season=season, rows=name)
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    real, shares = pd.DataFrame(real), pd.DataFrame(shares)
    real.to_csv(wd.OUT / "playoff_checks_seasons.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print("\npossessions a season and the share in the setting:")
    print(shares.groupby("rows", sort=False)[["possessions", "in_setting"]].mean().round(3).to_string())
    part = real[(real.end == "defense") & (real.what == "playoff difference")]
    table = lean.summarize(part, None, ["rows", "model", "together", "trait"])
    print("\n== defense, the difference in the setting, width free: positive means more under-rated in the setting")
    print(table.round(3).to_string(index=False))
    three = part[part.together == "three"].pivot_table(index=["rows", "model", "season"], columns="trait",
                                                       values="value").reset_index()
    three["contrast"] = three.steals_per100 - three.blocks_per100 - three.height_in
    rows = []
    for (name, model), group in three.groupby(["rows", "model"], sort=False):
        row = dict(rows=name, model=model) | lean.across_seasons(group.set_index("season").contrast)
        for label, lo, hi in m15.ERAS[1:]:
            row[label] = group[(group.season >= lo) & (group.season <= hi)].contrast.mean()
        rows.append(row)
    contrast = pd.DataFrame(rows)
    contrast["in_standard_errors"] = contrast["mean"] / contrast["standard_error"]
    print("\n== the contrast: the three-way fit's steals difference minus its blocks and height differences")
    print(contrast.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
