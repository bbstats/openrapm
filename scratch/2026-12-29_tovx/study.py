"""TOvX, turnovers over expected: how well a player's other offensive stats say how often he should turn it over.

The owner, 2026-12-29: "Use gbdt exact same methodology as the height / weight thing to show turnovers minus those
expected from all other (independent) stats ... how many turnovers do you get relative to what we would expect given
your (other) offensive stats".

The height and weight estimate's arrangement (data/panel.body_estimate_lines): offense rows of the finished seasons,
inputs and target less their season's possession-weighted mean, weighted by possessions, a player estimated by the
model fitted without his group (player_id % 5) and without the rated season and the seasons within one of it.  Its
model is a straight line; here the trees are held against it.  Scored on the held-out players alone:
    r2     1 - weighted squared miss / weighted squared turnovers, both centered on the season
    yoy    the correlation of a player's TOvX one season and the next, both seasons with 1,000 possessions or more

    .venv/Scripts/python scratch/2026-12-29_tovx/study.py
"""
from __future__ import annotations

import time

import lightgbm
import numpy as np
import pandas as pd

from openrapm.data.panel import _ridge_line, _season_centred

OUT = "outputs/tovx"
TARGET = "turnovers_per100"
# Every offensive count of the panel that holds no turnover.  Left out as not independent: offensive_fouls and
# stolen_turnovers, each a kind of turnover, and every column built from turnovers.
BOX = ["threes_made_per100", "threes_missed_per100", "twos_made_per100", "twos_missed_per100",
       "free_throws_made_per100", "free_throws_missed_per100", "off_rebounds_per100", "assists_per100"]
PLAYS = ["assisted_points_per100", "unassisted_points_per100", "corner_threes_attempted_per100",
         "above_break_threes_attempted_per100", "assisted_threes_made_per100", "unassisted_threes_made_per100",
         "assists_to_rim_per100", "assists_to_mid_range_per100", "assists_to_corner_threes_per100",
         "assists_to_above_break_threes_per100", "trips_without_make_per100", "unassisted_makes_inside_per100",
         "unassisted_makes_two_per100", "late_clock_attempts_per100", "transition_attempts_per100",
         "putback_attempts_per100", "and_ones_per100", "assisted_makes_inside_per100_uncentred",
         "assisted_makes_two_per100_uncentred", "misses_inside_per100_uncentred", "misses_two_per100_uncentred",
         "shots_blocked_per100", "three_shot_trips_per100"]
OFFENSE = [*BOX, *PLAYS]
TRACKING = ["drives_vs_league_avg", "potential_assists_vs_league_avg", "passes_made_vs_league_avg",
            "touches_vs_league_avg", "paint_touches_vs_league_avg", "post_touches_vs_league_avg",
            "elbow_touches_vs_league_avg", "minutes_with_ball_vs_league_avg"]
GROUPS, NEAR = 5, 1
BASE = dict(subsample=1.0, colsample_bytree=1.0, n_jobs=4, deterministic=True, force_row_wise=True, verbosity=-1)
TREES = {
    "trees, 7 leaves": dict(n_estimators=400, learning_rate=0.05, num_leaves=7, min_child_samples=100, reg_lambda=10),
    "trees, 15 leaves": dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=100, reg_lambda=10),
    "trees, line in each leaf": dict(n_estimators=200, learning_rate=0.05, num_leaves=5, min_child_samples=300,
                                     reg_lambda=10, linear_tree=True, linear_lambda=10.0),
}


def boosted(params):
    def fit(x, y, w):
        model = lightgbm.LGBMRegressor(**{**BASE, **params}).fit(x, y, sample_weight=w / w.mean())
        return model.predict
    return fit


def line(x, y, w):
    weights = _ridge_line(x, y[:, None], w)[:, 0]
    return lambda new: new @ weights


def crossfit(x, y, w, years, group, fit) -> np.ndarray:
    expected = np.full(len(y), np.nan)
    for season in np.unique(years):
        far = np.abs(years - season) > NEAR
        for g in range(GROUPS):
            read = (years == season) & (group == g)
            train = far & (group != g)
            expected[read] = fit(x[train], y[train], w[train])(x[read])
    return expected


def weighted_r2(y, e, w):
    return 1.0 - (w * (y - e) ** 2).sum() / (w * y ** 2).sum()


def year_over_year(rows, values, least=1000):
    frame = pd.DataFrame({"p": rows.player_id, "s": rows.season.astype(int), "w": rows.possessions, "v": values})
    frame = frame[frame.w >= least]
    pairs = frame.merge(frame.assign(s=frame.s - 1), on=["p", "s"], suffixes=("", "_next"))
    return pairs.v.corr(pairs.v_next), len(pairs)


def main():
    panel = pd.read_parquet("outputs/season_panel.parquet")
    rows = panel[(panel.side == "O") & (panel.possessions > 0) & (panel.season.astype(int) <= 2026)].reset_index(drop=True)
    w, years = rows.possessions.to_numpy(float), rows.season.to_numpy(int)
    group = rows.player_id.to_numpy(np.int64) % GROUPS
    missing = rows[OFFENSE + [TARGET]].isna().sum()
    print("rows", len(rows), "missing values:", missing[missing > 0].to_dict())
    y = _season_centred(rows[[TARGET]].astype(float), years, w)[TARGET].to_numpy()

    def inputs(columns):
        return _season_centred(rows[columns].astype(float), years, w)

    attempts = pd.DataFrame({
        "attempts": rows[["twos_made_per100", "twos_missed_per100", "threes_made_per100", "threes_missed_per100"]].sum(axis=1)
        + 0.44 * rows[["free_throws_made_per100", "free_throws_missed_per100"]].sum(axis=1), "assists": rows.assists_per100})
    offense = inputs(OFFENSE).fillna(0.0).to_numpy()
    arms = {"line, attempts and assists": (_season_centred(attempts, years, w).to_numpy(), line),
            "line, box stats": (inputs(BOX).to_numpy(), line),
            "line, all offense": (offense, line),
            **{name: (offense, boosted(params)) for name, params in TREES.items()}}
    eras = {"1997-2006": years <= 2006, "2007-2016": (years > 2006) & (years <= 2016), "2017-2026": years > 2016}
    regular = w >= 1000
    table, kept = [], {}
    for name, (x, fit) in arms.items():
        started = time.time()
        expected = crossfit(x, y, w, years, group, fit)
        kept[name] = expected
        repeat, n = year_over_year(rows, y - expected)
        table.append({"model": name, "r2": weighted_r2(y, expected, w),
                      **{era: weighted_r2(y[m], expected[m], w[m]) for era, m in eras.items()},
                      "rmse_regulars": np.sqrt(np.average((y - expected)[regular] ** 2, weights=w[regular])),
                      "yoy": repeat, "seconds": time.time() - started})
        print(pd.DataFrame(table).round(3).tail(1).to_string(index=False, header=len(table) == 1), flush=True)
    print("turnovers themselves, year over year:", [round(v, 3) for v in year_over_year(rows, y)])
    out = rows[["player_id", "season", "possessions"]].assign(turnovers=y, **kept)
    import os
    os.makedirs(OUT, exist_ok=True)
    out.to_parquet(f"{OUT}/study.parquet")
    pd.DataFrame(table).to_csv(f"{OUT}/study.csv", index=False)


if __name__ == "__main__":
    main()
