"""Experiment 147's two inputs as the package builds them (data/matchups.matchup_defence_inputs) against the values
the wing defense study screened, fold by fold.

The study's values: attackers_guarded_self_creation_per100_raw of outputs/wing_defense/fold_traits less faced of
outputs/wing_defense/faced, and matchup_turnovers_forced_per100 of outputs/wing_defense/results_traits, all built on
the folds of `rd143_within`.  The package's: from the fit games of the same folds of `rebuilt_base_within`, the folds
the line is fitted on, with the stint rows and the fold's players file the line command reads.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/47_package_inputs_check.py [--seasons 2024]

Prints, per season, the largest gap of each input over every fold and player, and how many players have a value on one
side only; exits 1 when a gap is above 1e-9 or a player is on one side only.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm import second_prior  # noqa: E402
from openrapm.commands.build import season_lineup_rows  # noqa: E402
from openrapm.commands.second_prior import fold_players  # noqa: E402
from openrapm.data.matchups import matchup_defence_inputs  # noqa: E402

FOLDS = wd.ROOT / "outputs/within/rebuilt_base_within"
GUARDED, TURNOVERS = second_prior.MATCHUP_DEFENCE
TOLERANCE = 1e-9


def study_values(season: int) -> pd.DataFrame:
    """repeat, fold, player_id -> the two inputs as the screen read them."""
    role = pd.read_parquet(wd.OUT / "fold_traits" / f"{season}.parquet").set_index(["repeat", "fold", "player_id"])
    faced = pd.read_parquet(wd.OUT / "faced" / f"{season}.parquet").set_index(["repeat", "fold", "player_id"]).faced
    traits = pd.read_parquet(wd.OUT / "results_traits" / f"{season}.parquet").set_index(["repeat", "fold", "player_id"])
    out = pd.DataFrame({GUARDED: role["attackers_guarded_self_creation_per100_raw"] - faced.reindex(role.index),
                        TURNOVERS: traits["matchup_turnovers_forced_per100"].reindex(role.index)})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--seasons", default="2018,2019,2020,2021,2022,2023,2024,2025,2026")
    args = parser.parse_args()
    wd.low_priority()
    cfg = wd.config()
    started, failed = time.time(), False
    for season in (int(s) for s in args.seasons.split(",")):
        study = study_values(season)
        stints = season_lineup_rows(cfg, season)
        game = stints.game_id.astype(str)
        folds = pd.read_parquet(FOLDS / f"folds_{season}.parquet")
        folds.index = folds.index.astype(str)
        gaps, one_side, counted = {GUARDED: 0.0, TURNOVERS: 0.0}, 0, 0
        for repeat in range(folds.shape[1]):
            column = folds[f"r{repeat}"]
            for fold in sorted(column.unique()):
                fit = set(column.index[column != fold])
                players = fold_players(FOLDS, f"{season}_r{repeat}_f{fold}")
                mine = matchup_defence_inputs(cfg, season, stints[game.isin(fit).to_numpy()],
                                              players[players.side == "O"])
                theirs = study.xs((repeat, fold), level=("repeat", "fold"))
                both = mine.join(theirs, how="outer", lsuffix="_mine", rsuffix="_study")
                for name in (GUARDED, TURNOVERS):
                    a, b = both[f"{name}_mine"].to_numpy(float), both[f"{name}_study"].to_numpy(float)
                    one_side += int((np.isfinite(a) != np.isfinite(b)).sum())
                    have = np.isfinite(a) & np.isfinite(b)
                    counted += int(have.sum())
                    gaps[name] = max(gaps[name], float(np.max(np.abs(a[have] - b[have]))) if have.any() else 0.0)
        bad = one_side > 0 or max(gaps.values()) > TOLERANCE
        failed |= bad
        print(f"{season}: {folds.shape[1] * column.nunique()} folds, {counted:,} values; largest gap "
              f"{GUARDED} {gaps[GUARDED]:.1e}, {TURNOVERS} {gaps[TURNOVERS]:.1e}; on one side only {one_side}"
              f"{'  <-- FAILS' if bad else ''} ({time.time() - started:.0f}s)", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
