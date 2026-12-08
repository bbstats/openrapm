"""Who each player guarded, rebuilt for every fold of the within-season test from the fold's fit games alone, so no
held-back game is in it: the eight matchup inputs of data/matchups.py (the owner's of 2026-10-28), padded as the
package pads them and unpadded.

The per-game matchup files are the ones fetched again on 2026-12-08 into data/matchups_refetch (2018-2026).  The
folds are the incumbent's, outputs/within/rd143_within: `folds_<season>.parquet` says which fold of each repeat holds
a game back; a fold's fit games are every other game of the season, regular season and playoffs.

Partners (each attacker's height, self-creation and offensive possessions) come from the fold's own players file, so
they too are from the fit games.  Total creation is self-creation plus the fold's estimated potential assists, which
the fold file holds measured from the average player; the season's lowest value is added back so nobody is below 0
(an approximation; the self-creation columns are the ones the study reads first).

    .venv/Scripts/python scratch/2026-12-08_wing_defense/06_fold_traits.py --first=2018 --last=2026

Writes outputs/wing_defense/fold_traits/<season>.parquet: repeat, fold, player_id, the eight inputs padded, the same
eight unpadded with the suffix _raw, matchup_possessions (his matchup possessions as a defender in the fit games), and
self_creation_volume and total_creation_volume (his created shots per game in the fit games, the number the package
ranks a team's attackers by to name its top creator).
A season on disk is skipped; a season whose per-game files are not all on disk is skipped and named.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402
from openrapm.data.ingest import game_table, load_gamelog, played_phases  # noqa: E402
from openrapm.data.matchups import matchup_inputs  # noqa: E402
from openrapm.features import MATCHUP_GAME_INPUTS  # noqa: E402

WITHIN = wd.ROOT / "outputs/within/rd143_within"
SLOTS = [f"{side}{k}" for side in "ha" for k in range(1, 6)]


def season_tables(season: int) -> tuple:
    cfg = wd.config()
    phases = played_phases(season, cfg)
    games = pd.concat([game_table(load_gamelog(season, phase, cfg)) for phase in phases], ignore_index=True)
    games = games.assign(game_id=games.game_id.astype(str))
    stints = pd.concat([pd.read_parquet(wd.ROOT / f"data/stints/{season}_{phase}.parquet",
                                        columns=["game_id", *SLOTS, "poss_h", "poss_a"]) for phase in phases],
                       ignore_index=True)
    stints = stints.assign(game_id=stints.game_id.astype(str))
    return games, stints


def partners_of(players: pd.DataFrame) -> pd.DataFrame:
    offence = players[players.side == "O"].set_index("player_id")
    passes = offence.potential_assists_estimated_per100
    return pd.DataFrame({"height_in": offence.height_in.astype(float),
                         "self_creation_per100": offence.self_creation_per100.astype(float),
                         "total_creation_per100": offence.self_creation_per100 + passes - passes.min(),
                         "possessions": offence.poss_off.astype(float)})


def main(argv=None) -> int:
    use_utf8()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--first", type=int, default=2018)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args(argv)
    out = wd.OUT / "fold_traits"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with one_thread():
        for season in range(args.first, args.last + 1):
            target = out / f"{season}.parquet"
            if target.exists():
                print(f"  {season}: on disk", flush=True)
                continue
            folds = pd.read_parquet(WITHIN / f"folds_{season}.parquet")
            folds.index = folds.index.astype(str)
            on_disk = {path.stem for path in wd.game_folder(season).glob("*.parquet")}
            missing = sorted(set(folds.index) - on_disk)
            if missing:
                print(f"  {season}: {len(missing)} of {len(folds)} games have no matchup file yet, skipped", flush=True)
                continue
            pairs = wd.game_matchups(season).rename(columns={"poss": "matchup_possessions"})
            pairs = pairs[["game_id", "attacker_team_id", "attacker_id", "defender_id", "matchup_possessions"]]
            games, stints = season_tables(season)
            rows = []
            for repeat in range(folds.shape[1]):
                column = folds[f"r{repeat}"]
                for fold in sorted(column.unique()):
                    fit = set(column.index[column != fold])
                    players = pd.read_parquet(WITHIN / f"players_{season}_r{repeat}_f{fold}.parquet",
                                              columns=["player_id", "side", "height_in", "self_creation_per100",
                                                       "potential_assists_estimated_per100", "poss_off"])
                    partners = partners_of(players)
                    fit_pairs = pairs[pairs.game_id.isin(fit)].reset_index(drop=True)
                    fit_stints = stints[stints.game_id.isin(fit)]
                    padded = matchup_inputs(fit_pairs, partners, fit_stints, games)
                    raw = matchup_inputs(fit_pairs, partners, fit_stints, games, pad=0.0).add_suffix("_raw")
                    frame = padded.join(raw)
                    frame["matchup_possessions"] = fit_pairs.groupby("defender_id").matchup_possessions.sum() \
                        .reindex(frame.index).fillna(0.0)
                    # the number the package ranks a team's attackers by to name its top creator (matchups.py)
                    played = fit_pairs.groupby("attacker_id").game_id.nunique().reindex(partners.index)
                    per_game = partners.possessions / played / 100.0
                    frame["self_creation_volume"] = (partners.self_creation_per100 * per_game).reindex(frame.index)
                    frame["total_creation_volume"] = (partners.total_creation_per100 * per_game).reindex(frame.index)
                    frame.insert(0, "fold", np.int8(fold))
                    frame.insert(0, "repeat", np.int8(repeat))
                    rows.append(frame.reset_index())
            table = pd.concat(rows, ignore_index=True)
            table.to_parquet(target, index=False)
            print(f"  {season}: {len(table):,} rows, {table.groupby(['repeat', 'fold']).ngroups} folds "
                  f"({time.time() - started:.0f}s)", flush=True)
    assert len(MATCHUP_GAME_INPUTS) == 8
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
