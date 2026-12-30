"""TOvX, turnovers over expected: a player's turnovers per 100 possessions less what his other offensive stats expect.

The owner, 2026-12-29: "I want TOvX (turnovers vs expected).  Use gbdt exact same methodology as the height / weight
thing to show turnovers minus those expected from all other (independent) stats.  Eventually to be used as potential
openrapm feature. but for now just on the site - how many turnovers do you get relative to what we would expect given
your (other) offensive stats".  No rating reads it.

How the expected turnovers are made, the height and weight estimate's arrangement (panel.body_estimate_lines):
    the rows      each player's offense row of the season panel, his padded rates per 100 possessions, regular season
                  and playoffs; every rate less its season's possession-weighted mean, so an average player is 0
    the inputs    `OFFENSE`, 31 offensive counts that hold no turnover: shots by kind, free throws, offensive rebounds,
                  assists by kind, who set up his makes, when in the possession he shot
    the model     that estimate's straight line (panel._ridge_line), then 50 small LightGBM trees fitted on what the
                  line leaves, both weighted by possessions
    who fits it   a player's expected turnovers come from the model fitted without his fifth of the players
                  (player_id % 5) and without the rated season and the seasons within one of it, on finished seasons
TOvX is his turnovers less that, above 0 for more turnovers than expected.

Left out because they are turnovers or hold them: offensive_fouls and stolen_turnovers, each a kind of turnover, and the
tracking dashboards, whose touches less passes less shots come close to his turnovers (scratch/2026-12-29_tovx/
tracking_pair.py) and which start in 2014.

On held-out players of 1997 to 2026 the expected turnovers account for 69% of the spread in turnovers: the straight line
alone 68.7%, trees alone 68.1%, attempts and assists alone 53% (notes/DECISIONS.md, "Check: TOvX").

Example: Draymond Green, 2026: 4.61 turnovers per 100, 1.83 more than the average player; his other stats expect 0.10
more; TOvX +1.73.  Shai Gilgeous-Alexander: 0.59 more than average where 1.48 is expected; TOvX -0.89.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..box_prior import fit_lightgbm
from .panel import _ridge_line, _season_centred

TURNOVERS = "turnovers_per100"
OFFENSE = [
    "threes_made_per100", "threes_missed_per100", "twos_made_per100", "twos_missed_per100", "free_throws_made_per100",
    "free_throws_missed_per100", "off_rebounds_per100", "assists_per100", "assisted_points_per100",
    "unassisted_points_per100", "corner_threes_attempted_per100", "above_break_threes_attempted_per100",
    "assisted_threes_made_per100", "unassisted_threes_made_per100", "assists_to_rim_per100",
    "assists_to_mid_range_per100", "assists_to_corner_threes_per100", "assists_to_above_break_threes_per100",
    "trips_without_make_per100", "unassisted_makes_inside_per100", "unassisted_makes_two_per100",
    "late_clock_attempts_per100", "transition_attempts_per100", "putback_attempts_per100", "and_ones_per100",
    "assisted_makes_inside_per100_uncentred", "assisted_makes_two_per100_uncentred", "misses_inside_per100_uncentred",
    "misses_two_per100_uncentred", "shots_blocked_per100", "three_shot_trips_per100"]
GROUPS = 5          # a player's group: player_id % 5; his expected turnovers come from the model fitted without it
NEAR = 1            # a season's model never trains on it or the seasons within 1 of it
TREES = dict(n_estimators=50, learning_rate=0.05, num_leaves=7, min_child_samples=300, reg_lambda=10)


def fit_expected(inputs: np.ndarray, turnovers: np.ndarray, weights: np.ndarray):
    """The function from rows of inputs to expected turnovers: the straight line, plus the trees fitted on what it
    leaves."""
    line = _ridge_line(inputs, turnovers[:, None], weights)[:, 0]
    trees = fit_lightgbm(TREES, inputs, turnovers - inputs @ line, weights)
    return lambda rows: rows @ line + trees.predict(rows)


def turnovers_over_expected(panel: pd.DataFrame, trainable) -> pd.DataFrame:
    """player_id, season, turnovers, expected and over_expected, all per 100 possessions and the first two against the
    season's average player: one row per offense row of `panel` with possessions, every season of it.  The models
    train on the seasons in `trainable` alone, the finished ones (`panel.panel_and_trainable_seasons`).

    Example: 2027's players are read by five models fitted on 1997 to 2025, 2026 being next to it."""
    rows = panel[(panel["side"] == "O") & (panel["possessions"] > 0)].reset_index(drop=True)
    weights = rows["possessions"].to_numpy(float)
    seasons = rows["season"].to_numpy(dtype=int)
    group = rows["player_id"].to_numpy(dtype=np.int64) % GROUPS
    turnovers = _season_centred(rows[[TURNOVERS]].astype(float), seasons, weights)[TURNOVERS].to_numpy()
    inputs = _season_centred(rows[OFFENSE].astype(float), seasons, weights).fillna(0.0).to_numpy()
    finished = np.isin(seasons, sorted(int(season) for season in trainable))
    expected = np.full(len(rows), np.nan)
    for season in np.unique(seasons):
        far = finished & (np.abs(seasons - season) > NEAR)
        for g in range(GROUPS):
            his, train = (seasons == season) & (group == g), far & (group != g)
            if his.any() and train.any():
                expected[his] = fit_expected(inputs[train], turnovers[train], weights[train])(inputs[his])
    return pd.DataFrame({"player_id": rows["player_id"].to_numpy(), "season": seasons, "turnovers": turnovers,
                         "expected": expected, "over_expected": turnovers - expected})
