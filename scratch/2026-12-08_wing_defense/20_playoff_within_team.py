"""Beside 15: the playoff difference of steals, blocks and height, read inside each playoff team.  1997-2026.

15's playoff fit lets a trait's lean differ on playoff stints.  A team's level in that fit is one for the whole
season, so the difference mixes two things: inside a team's playoff lineups (its fives with more of the trait defend
worse than their ratings say), and between teams (the teams with more of the trait did worse in the playoffs than
their ratings).  Here each playoff team gets its own playoff level on both ends, which leaves the first alone; 15's own
fit is run beside it on the same rows.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/20_playoff_within_team.py [--draws=100]

Writes outputs/wing_defense/playoff_within_team_seasons.csv and playoff_within_team_null.parquet.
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

spec = importlib.util.spec_from_file_location("settings_box_lean", HERE / "15_settings_box_lean.py")
m15 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m15)

READ = ("steals_per100", "blocks_per100", "height_in")
ENDS = ("offense", "defense")


def playoff_teams(folds: list) -> list:
    teams = set()
    for fold in folds:
        g = fold.stints[fold.stints.playoffs == 1]
        teams |= set(g.team_def) | set(g.team_off)
    return sorted(teams)


def with_teams(columns, fixed: list, teams: list):
    def both(k, fold):
        out = columns(k, fold)
        playoffs = fixed[k]["flags"]["playoffs"]
        out["playoffs.time_off"] = playoffs * fold.stints.playing_time.to_numpy(float)
        out["playoffs.time_def"] = playoffs * fold.stints.playing_time_def.to_numpy(float)
        for team in teams:
            out[f"po_def.{team}"] = playoffs * (fold.stints.team_def == team).to_numpy(float)
            out[f"po_off.{team}"] = playoffs * (fold.stints.team_off == team).to_numpy(float)
        return out
    return both


def models(teams: list) -> dict:
    levels = [f"po_{side}.{team}" for team in teams for side in ("def", "off")]
    out = {}
    for trait in READ:
        base = [f"{trait}|{end}" for end in ENDS] + [f"{trait}.x.playoffs|{end}" for end in ENDS] \
            + ["playoffs.sum_off", "playoffs.sum_def"]
        out[f"playoffs::{trait}"] = base
        out[f"playoffs own-team::{trait}"] = base + levels
        # and with playing time's own slope in the playoffs (the audit of 2026-12-08, see 09)
        out[f"playoffs own-team, time::{trait}"] = base + levels + ["playoffs.time_off", "playoffs.time_def"]
    return out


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
            teams = playoff_teams(data.folds)
            own = m15.columns_from(lambda k, fold: fold.players[list(m15.TRAITS)].to_numpy(float), fixed)
            real += m15.signed(data.fit(with_teams(own, fixed, teams), models(teams)), season=season)
            players = np.unique(np.concatenate([f.ids for f in data.folds]))
            for draw, permutation in enumerate(permutations):
                donated = careers.donated(permutation, players, season)
                shuffled = m15.columns_from(lambda k, fold: donated.reindex(fold.ids).to_numpy(float), fixed)
                null += m15.signed(data.fit(with_teams(shuffled, fixed, teams), models(teams)), season=season,
                                   draw=draw)
            print(f"  {season}: {len(teams)} playoff teams ({time.time() - started:.0f}s)", flush=True)
    real, null = pd.DataFrame(real), pd.DataFrame(null)
    real.to_csv(wd.OUT / "playoff_within_team_seasons.csv", index=False)
    null.to_parquet(wd.OUT / "playoff_within_team_null.parquet", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    keys = ["stage", "run", "model", "trait", "what", "end"]
    for label, lo, hi in m15.ERAS:
        part = real[(real.season >= lo) & (real.season <= hi)]
        shuffled = null[(null.season >= lo) & (null.season <= hi)] if len(null) else None
        if not len(part):
            continue
        table = lean.summarize(part, shuffled, keys).drop(columns="stage")
        table = table[table.what == "difference in the setting"]
        print(f"\n== {label}, the playoff difference: positive means more under-rated in the playoffs")
        for end in ("defense", "offense"):
            print(f"{end}:")
            print(table[table.end == end].drop(columns=["end", "what"]).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
