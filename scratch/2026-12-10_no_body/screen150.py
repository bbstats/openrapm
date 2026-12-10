"""Read-only: stand-ins for height and weight as Box Adj inputs, scored on the within-season test by the package's own
code (experiment 150, step 1's screen; the owner, 2026-12-10: "only 'stuff on the court' as inputs ... i think both
are decently estimable from other variables anyway").  After scratch/2026-12-08_wing_defense/33_screen.py, experiment
143's direct screen.  A screen that ranks; it decides nothing.

Words used below
    the line        Box Adj's straight line fitted on the within-season test (rating_line.py): `--line`, on the
                    inputs `--inputs`, fitted on the folds `--folds` rated with the saved boosters `--models`
    the body line   the same on the list that still holds height_in and weight_lb (`--body-line`), fitted on the
                    same folds
    fold            three quarters of a season's games rated (the fit games), the quarter held back scored
                    (commands/within_season.py); 12 a season
    shuffled copy   a candidate moved among the fold's players at random, each column and end by its own
                    permutation: the same spread and the same missing seasons, nothing about the player
    the cost        per rated season, the line's error on the within-season test less the body line's: what taking
                    height and weight out of Box Adj costs there

Each fold behind the line gets its share of the test's normal equations (commands.second_prior.input_rating_sums) over
the line's inputs followed by every candidate and its shuffled copy, on both ends.  The first 2 + 2 x K columns, K the
line's inputs an end, must give back the line's own sums_<season>.npz: `build` checks it every season and `read`
refuses a season whose largest relative gap is 1e-9 or more.

The candidates, one number per player from his offense row of the fold's players file, the row the line reads its box
rates from, each rebuilt from the fold's fit games alone (data/panel.season_panel handed the fit games; the folds'
leak checks "play-by-play parts", "self-creation", "fouls and blocked shots" and "hustle" hold it):

    play-by-play counts  every per-100 count of the play-by-play caches (data/event_counts.py, creation_counts.py,
                         foul_counts.py) that is not an input of the box-score prior's shipped lists or of Box Adj's,
                         less the left-outs below and less a count the same as one already in (correlation 0.999 or
                         more within season on the full-season panel, `DUPLICATE`): putbacks, his shots that get
                         blocked, blocks at the rim, loose-ball fouls and the rest.  Goaltends start in 2002
    hustle               the 9 hustle counts of the box-score prior's lists (features.HUSTLE_OFFENCE, HUSTLE_DEFENCE),
                         summed over the fit games' hustle box scores, 2017 on; a fold of 2016 or before has none
    estimate             height_in_from_stats and weight_lb_from_stats: a straight line from the play-by-play counts
                         to the listings.  Fitted by weighted least squares, weights his possessions, on the offense
                         rows of the full-season panel, counts and listings centered within season, a ridge penalty of
                         1e-4 of the mean diagonal on standardized columns.  One line per rated season and player
                         group, player_id % 5: a player's estimate in a rated season reads the line fitted without his
                         group and without the rated season and its neighbors, so neither his own listing nor anything
                         from the rated season's games reaches his number.  Example: rating 2019, a player of group 3
                         reads the line fitted on groups 0, 1, 2 and 4 of every finished season but 2018-2020.  Applied
                         to each fold's counts, centered on the fold
    A missing value stands at the mean of the end's players, as 33_screen.py fills them; a season without the column
    reads 0 for everyone.

Left out (`LEFT_OUT`, written to names.json with the reason): every tracking column, the 5 the per-game tracking box
score holds included (raw/dashboards/tracking/games is not on disk, so a fold scales the season's total by the fit
games' share of its possessions and reads the held-back games: data/dashboard_rates.py); self-creation's expected
passes and the estimated self-creation built on them (the season's assisted share of made shots by spot and situation,
over all its games, held-back ones included); the counts over expected (a count less a straight line through the
fold's players on box rates Box Adj already reads, so beside them it adds nothing the count does not: goaltends, shots
blocked and three-shot trips are candidates themselves, blocks, steals, assists and turnovers are in Box Adj); the
estimated potential assists (a fixed sum of the four assists-by-zone counts); the uncentered twins of centered counts
(the centered count plus the season's level, which the line's team-free inputs take out); every listing.

`read` solves each line for every rated season on the seasons more than one from it, each counted
second_prior.season_weight(other, rated, 8), at the line's penalty, and scores it on the rated season's own sums
(second_prior.season_coefficients' rule).  A column the rated season does not have, one with no spread in its own sums,
is left out of that season's solve, as second_prior.missing_columns leaves the matchup inputs out before 2018: the hustle
counts before 2017 and goaltends before 2002, so such a season keeps the line it has without them.  The line's own
errors are recomputed from its own sums by the package's functions and must match the screen's to 1e-8.

For each addition (each family whole, then each column alone, always on both ends) and its shuffled copy: the change
in the test's error against the line, paired by rated season, by era and over all 30, its standard error over seasons
and the seasons better; the share of the cost it gets back, -change / cost on the era's means.  A change below 0 is
better; a share of 1 gets the whole cost back.

    .venv/Scripts/python -I scratch/2026-12-10_no_body/screen150.py prepare
    .venv/Scripts/python -I scratch/2026-12-10_no_body/screen150.py build [--seasons 2001,2019]
    .venv/Scripts/python -I scratch/2026-12-10_no_body/screen150.py read

The defaults are the real run's: --models oncourt150_base --folds oncourt150_base_early,oncourt150_base_within
--line oncourt150_line --inputs context_types_no_age_no_body_team_zones_defence_only_matchups_centred
--body-line oncourt150_line_body --tag oncourt150_screen.  `build` and `read` take their settings from the folder's
names.json; a flag that differs from it stops the run.  Writes outputs/direct/<tag>/: names.json, estimate.json,
within.csv, season_<season>.npz, screen.csv (one row per addition and era), screen_seasons.csv (one per addition and
rated season).
"""
import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd

from openrapm import features, rating_line, second_prior
from openrapm.commands.build import season_lineup_rows, step4_folds
from openrapm.commands.early_columns import line_within_layer
from openrapm.commands.second_prior import (
    PRIOR_TOLERANCE,
    RIDGE_TOLERANCE,
    RatingSeason,
    check_fit_designs,
    fold_inputs,
    fold_players,
    input_rating_sums,
)
from openrapm.commands.within_season import check_models, fold_settings, load_models, season_models
from openrapm.data.config import load_config, resolve
from openrapm.data.designs import DesignCache
from openrapm.data.panel import fit_designs, trainable_panel
from openrapm.data.second_prior_files import grams_directory, line_setup, rating_sums_path, read_rating_sums
from openrapm.data.within_folds import fold_games
from openrapm.prior_shrink import WITHIN_COLUMNS
from openrapm.rapm import design_blocks
from openrapm.settings import TEST

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-08_wing_defense"))
import wd  # noqa: E402  (low_priority)

sys.stdout.reconfigure(encoding="utf-8")
DEFAULTS = dict(models="oncourt150_base", folds="oncourt150_base_early,oncourt150_base_within", line="oncourt150_line",
                inputs="context_types_no_age_no_body_team_zones_defence_only_matchups_centred",
                body_line="oncourt150_line_body")
TAG = "oncourt150_screen"
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all 30", 1997, 2026))
EXCLUDE_NEAR = 1                    # the test setting: a rated season's line never trains on it or its neighbors
PENALTY = TEST.prior.second_prior_penalty
HALF_LIFE = TEST.prior.second_prior_halflife
GROUPS = 5                          # the estimate's player groups, player_id % 5
ESTIMATE_PENALTY = 1e-4             # the estimate's ridge penalty, times the mean diagonal of the standardized columns
DUPLICATE = 0.999                   # a count correlated this much with one already in, within season, is that count
GAP_TOLERANCE = 1e-9                # the line's columns against its own sums, largest relative gap
ERROR_TOLERANCE = 1e-8              # the screen's line against the line's own errors, relative

# self-creation's counts of what happened: all of features.CREATION_RATES but the expected passes
PURE_CREATION = [rate for rate in features.CREATION_RATES if not rate.startswith("expected_")]
# the play-by-play counts before the duplicates are dropped: the parts of the box counts, self-creation's counts
# (centered where the panel carries them so, level kept where it does not) and the fouls, goaltends, shots blocked and
# three-shot trips
PLAY_BY_PLAY_POOL = [*features.EVENT_RATES,
                     *(rate for rate in PURE_CREATION if rate in features.CREATION_INPUTS),
                     *(f"{rate}_uncentred" for rate in PURE_CREATION if rate not in features.CREATION_INPUTS),
                     *features.FOUL_RATES]
HUSTLE = list(dict.fromkeys([*features.HUSTLE_OFFENCE, *features.HUSTLE_DEFENCE]))
ESTIMATE = ["height_in_from_stats", "weight_lb_from_stats"]
LISTINGS = list(features.LISTED_BODY)
LEFT_OUT = {
    **{name: "tracking: a season total in today's folds; raw/dashboards/tracking/games is not on disk, so a fold "
             "scales the season's total by the fit games' share of its possessions and reads the held-back games "
             "(data/dashboard_rates.py)"
       for name in features.TRACKING_RATES},
    **{f"{rate}_uncentred": "expected passes: the season's assisted share of made shots by spot and situation over all "
                            "its games, held-back games included (data/creation_counts.cell_shares)"
       for rate in features.CREATION_RATES if rate.startswith("expected_")},
    features.CREATION_ESTIMATED[0]: "built on the expected passes",
    **{name: "a count less a straight line through the fold's players on box rates Box Adj already reads: beside "
             "them it adds nothing the count does not"
       for name in features.OVER_EXPECTED},
    "potential_assists_estimated_per100": "a fixed sum of the four assists-by-zone counts, which are in",
    **{name: "the centered count plus the season's level, which the line's team-free inputs take out"
       for name in [*features.UNCENTRED_EVENT_RATES, *(f"{rate}_uncentred" for rate in features.CREATION_INPUTS)]},
}


def out_dir(cfg: dict, tag: str) -> Path:
    return resolve(cfg, "outputs") / "direct" / tag


def chosen_settings(args, stored: dict | None = None) -> dict:
    """The run's settings: from names.json when the folder has one (a flag that differs stops the run), else the flags
    given and the real run's defaults."""
    out = {}
    for key, default in DEFAULTS.items():
        given = getattr(args, key, None)
        if stored is not None:
            if given is not None and given != stored[key]:
                raise SystemExit(f"--{key.replace('_', '-')} {given} differs from this folder's {stored[key]}: a screen "
                                 "on other settings goes in its own --tag")
            out[key] = stored[key]
        else:
            out[key] = default if given is None else given
    return out


def stored_run(args, cfg: dict) -> tuple[dict, Path]:
    """(names.json of the folder `--tag`, the folder), after checking the flags given against it."""
    out = out_dir(cfg, args.tag)
    path = out / "names.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: run `prepare` first")
    meta = json.loads(path.read_text(encoding="utf-8"))
    chosen_settings(args, meta)
    return meta, out


def input_set_of(names: list) -> str:
    """The second_prior.INPUT_SETS key whose list is `names` (two keys can share a list; either serves, since
    second_prior.missing_columns reads the names alone)."""
    for key, value in second_prior.INPUT_SETS.items():
        if list(value) == list(names):
            return key
    raise SystemExit(f"no second_prior.INPUT_SETS list is {names}")


# ------------------------------------------------------------------------------------------- the estimate
def season_centred(frame: pd.DataFrame, seasons, weights) -> pd.DataFrame:
    """`frame` less each column's possession-weighted mean within its season, over the rows that have the column;
    a missing value stays missing.

    Example: one season, two players of 300 and 100 possessions at 1.0 and 5.0: the mean is 2.0, so -1.0 and +3.0."""
    w = pd.Series(np.asarray(weights, dtype=float), index=frame.index)
    keys = np.asarray(seasons)
    top = frame.fillna(0.0).mul(w, axis=0).groupby(keys).transform("sum")
    bottom = frame.notna().astype(float).mul(w, axis=0).groupby(keys).transform("sum")
    return frame - top / bottom.where(bottom > 0)


def ridge_line(x: np.ndarray, y: np.ndarray, w: np.ndarray, penalty: float = ESTIMATE_PENALTY) -> np.ndarray:
    """(columns x targets): the weighted least squares of `y` on `x`, both centered so no intercept, each column scaled
    to one standard deviation and a ridge penalty of `penalty` x the mean diagonal, as rating_line._solve sets its
    own; a column with no spread gets 0."""
    weighted = x * w[:, None]
    gram = weighted.T @ x
    spread = np.diag(gram) / w.sum()
    scale = np.where(spread > 0, 1.0 / np.sqrt(np.where(spread > 0, spread, 1.0)), 0.0)
    gram = gram * np.outer(scale, scale)
    ridge = penalty * float(np.mean(np.diag(gram)))
    return np.linalg.solve(gram + ridge * np.eye(len(scale)), (weighted.T @ y) * scale[:, None]) * scale[:, None]


def fit_estimate(rows: pd.DataFrame, names: list, rated: list) -> tuple[dict, pd.DataFrame]:
    """({rated season: GROUPS x len(names) x 2, the line from the counts `names` to height and weight fitted without
    each player group and without the rated season and the seasons within `EXCLUDE_NEAR` of it}, the share of each
    listing's spread within season the estimate reproduces for the players and seasons left out of its fit, by era).
    `rows`: the full-season panel's offense rows with possessions, finished seasons only."""
    w = rows.possessions.to_numpy(float)
    seasons = rows.season.to_numpy()
    x = season_centred(rows[names].astype(float), seasons, w).fillna(0.0).to_numpy()
    y = season_centred(rows[LISTINGS].astype(float), seasons, w).to_numpy()
    known = np.isfinite(y).all(axis=1)
    group = rows.player_id.to_numpy(dtype=np.int64) % GROUPS
    coefficients, fitted = {}, np.full(y.shape, np.nan)
    for season in rated:
        far = known & (np.abs(seasons - season) > EXCLUDE_NEAR)
        coefficients[season] = np.stack([ridge_line(x[far & (group != g)], y[far & (group != g)],
                                                    w[far & (group != g)]) for g in range(GROUPS)])
        mine = seasons == season
        fitted[mine] = np.einsum("ij,ijk->ik", x[mine], coefficients[season][group[mine]])
    reach = []
    for era, first, last in ERAS:
        at = known & np.isfinite(fitted).all(axis=1) & (seasons >= first) & (seasons <= last)
        miss = ((y[at] - fitted[at]) ** 2 * w[at, None]).sum(axis=0)
        spread = (y[at] ** 2 * w[at, None]).sum(axis=0)
        reach.append(dict(era=era, **{f"{name}_share_reproduced": float(1.0 - a / b)
                                      for name, a, b in zip(LISTINGS, miss, spread)},
                          **{f"{name}_typical_miss": float(np.sqrt(a / w[at].sum()))
                             for name, a in zip(LISTINGS, miss)}))
    return coefficients, pd.DataFrame(reach)


def estimate_values(rows: pd.DataFrame, meta: dict, season: int) -> np.ndarray:
    """(players x 2): each player's height and weight from his counts in one fold of `season`, `rows` the fold's
    offense rows indexed by player id, centered on the fold's players weighted by possessions, by the line of his
    player group fitted without the season and its neighbors."""
    coefficients = np.asarray(meta["estimate_coefficients"][str(int(season))], dtype=float)
    w = rows.possessions.to_numpy(float)
    x = season_centred(rows[meta["pbp"]].astype(float), np.zeros(len(rows)), w).fillna(0.0).to_numpy()
    group = rows.index.to_numpy(dtype=np.int64) % GROUPS
    return np.einsum("ij,ijk->ik", x, coefficients[group])


# ------------------------------------------------------------------------------------------- prepare
def duplicates(rows: pd.DataFrame, pool: list, own: list) -> tuple[list, dict]:
    """(the pool less every count the same as one before it or as one of the line's own stats `own`, {dropped: what it
    duplicates}), the correlation read within season, weighted by possessions, on `rows`."""
    w = rows.possessions.to_numpy(float)
    names = [*own, *pool]
    x = season_centred(rows[names].astype(float), rows.season.to_numpy(), w).fillna(0.0).to_numpy()
    weighted = x * np.sqrt(w)[:, None]
    gram = weighted.T @ weighted
    norm = np.sqrt(np.diag(gram))
    corr = gram / np.outer(np.where(norm > 0, norm, 1.0), np.where(norm > 0, norm, 1.0))
    kept, dropped = [], {}
    at = {name: i for i, name in enumerate(names)}
    for name in pool:
        before = [*own, *kept]
        values = [corr[at[name], at[other]] for other in before]
        best = int(np.argmax(np.abs(values)))
        if abs(values[best]) >= DUPLICATE:
            dropped[name] = (f"the same count as {before[best]}, correlation {values[best]:.5f} within season on the "
                             "full-season panel")
        else:
            kept.append(name)
    return kept, dropped


def prepare(args) -> int:
    cfg = load_config()
    out = out_dir(cfg, args.tag)
    previous = json.loads((out / "names.json").read_text(encoding="utf-8")) if (out / "names.json").exists() else None
    settings = chosen_settings(args, previous) if previous is not None else chosen_settings(args)
    out.mkdir(parents=True, exist_ok=True)
    today = list(second_prior.INPUT_SETS[settings["inputs"]])
    record = line_setup(cfg, settings["line"], today)
    body = json.loads((grams_directory(cfg, settings["body_line"]) / "run.json").read_text(encoding="utf-8"))
    for tag, run in ((settings["line"], record), (settings["body_line"], body)):
        if run.get("target") != "rating" or run.get("models") != settings["models"] or run.get("folds") != settings["folds"]:
            raise SystemExit(f"outputs/second_prior/{tag} is not a line fitted on the rating with the boosters "
                             f"{settings['models']} on the folds {settings['folds']}: it reads {run.get('models')} on "
                             f"{run.get('folds')}, target {run.get('target')}")
    line_setup(cfg, settings["body_line"], body["inputs"])

    panel = trainable_panel(cfg)
    rows = panel[(panel.side == "O") & (panel.possessions > 0)].reset_index(drop=True)
    shipped = {name for side in ("O", "D") for name in features.FEATURE_SETS["hustle_no_three_pct_self_creation"][side]}
    already = sorted((shipped | set(today) | set(second_prior.INPUT_SETS[input_set_of(body["inputs"])]))
                     & set(PLAY_BY_PLAY_POOL))
    if already:
        raise SystemExit(f"{already} are inputs today and cannot be candidates")
    own = [name for name in second_prior.TYPES if name in today and name not in LISTINGS]
    pbp, dropped = duplicates(rows, PLAY_BY_PLAY_POOL, own)
    rated = [int(season) for season in record["seasons"]]
    begun = time.time()
    coefficients, reach = fit_estimate(rows, pbp, rated)
    fit_seconds = time.time() - begun
    candidates = [*pbp, *HUSTLE, *ESTIMATE]

    shrink = replace(TEST.shrink, folds_tag=settings["folds"])
    folds, where = step4_folds(cfg, shrink)
    last = max(fold.season for fold in folds)
    sample = fold_players(where[[f for f in folds if f.season == last][0].stem], [f for f in folds if f.season == last][0].stem)
    absent = [name for name in [*pbp, *HUSTLE] if name not in sample.columns]
    if absent:
        raise SystemExit(f"the folds' players files lack {absent}")
    within = line_within_layer(cfg, out, settings["folds"])

    per_side = [*today, *candidates, *(f"shuffled_{c}" for c in candidates)]
    names = ["O:fitted", "D:fitted", *(f"O:{c}" for c in per_side), *(f"D:{c}" for c in per_side)]
    raw = resolve(cfg, "raw") / "dashboards" / "tracking" / "games"
    meta = dict(**settings, tag=args.tag, seasons=rated, names=names, today=today,
                pbp=pbp, hustle=HUSTLE, estimate=ESTIMATE, candidates=candidates, scale=record["type_scale"],
                body_inputs=body["inputs"], left_out={**LEFT_OUT, **dropped},
                tracking_game_seasons=sorted(int(p.name) for p in raw.glob("*") if p.is_dir()) if raw.exists() else [],
                estimate_coefficients={str(season): value.tolist() for season, value in coefficients.items()},
                estimate_groups=GROUPS, estimate_penalty=ESTIMATE_PENALTY, estimate_exclude_near=EXCLUDE_NEAR)
    if previous is not None and any(out.glob("season_*.npz")) and json.loads(json.dumps(meta)) != previous:
        raise SystemExit(f"{out} holds seasons built on other columns or another estimate: take them away first, or "
                         "use another --tag")
    (out / "names.json").write_text(json.dumps(meta, indent=0), encoding="utf-8")
    (out / "estimate.json").write_text(json.dumps(dict(
        counts=pbp, listings=LISTINGS, groups=GROUPS, penalty=ESTIMATE_PENALTY, exclude_near=EXCLUDE_NEAR,
        rated_seasons=rated, panel_seasons=[int(rows.season.min()), int(rows.season.max())], rows=len(rows),
        fit_seconds=round(fit_seconds, 2), reach=reach.to_dict(orient="records")), indent=1), encoding="utf-8")

    pd.set_option("display.width", 250)
    print(f"the line {settings['line']}: {len(today)} inputs an end; the body line {settings['body_line']}: "
          f"{len(body['inputs'])}; folds {settings['folds']}, boosters {settings['models']}")
    print(f"play-by-play counts: {len(pbp)} of a pool of {len(PLAY_BY_PLAY_POOL)}; dropped as duplicates:")
    for name, why in dropped.items():
        print(f"  {name}: {why}")
    print(f"hustle: {len(HUSTLE)}; estimate: {len(ESTIMATE)}; {len(candidates)} candidates an end, {len(names)} columns")
    print(f"per-game tracking box scores on disk for the seasons {meta['tracking_game_seasons'] or 'none'}")
    print(f"the estimate, from {len(pbp)} counts, {len(rows):,} player-seasons {rows.season.min()}-{rows.season.max()}, "
          f"{len(coefficients) * GROUPS} lines fitted in {fit_seconds:.1f}s, one per rated season and player group; "
          "share of each listing's spread within season reproduced for the players and seasons left out of the fit:")
    print(reach.round(3).to_string(index=False))
    print(f"within layer: {len(within)} seasons; wrote {out}")
    return 0


# ------------------------------------------------------------------------------------------- build
def candidate_values(players: pd.DataFrame, meta: dict, season: int) -> pd.DataFrame:
    """player_id -> every candidate of one fold of `season`, from his offense row of its players file: the fit
    games'."""
    rows = players[players.side == "O"].drop_duplicates("player_id").set_index("player_id")
    table = rows[[*meta["pbp"], *meta["hustle"]]].astype(float)
    estimate = estimate_values(rows, meta, season)
    for j, name in enumerate(meta["estimate"]):
        table[name] = estimate[:, j]
    return table[meta["candidates"]]


def with_candidates(inputs: dict, meta: dict, values: pd.DataFrame, rng) -> dict:
    """{"O", "D"}: the line's inputs followed by every candidate and its shuffled copy, one row per player of
    `inputs`.  A player with no value stands at the end's mean; a column nobody has reads 0 (33_screen.py's rule)."""
    out = {}
    for side in ("O", "D"):
        frame = inputs[side]
        mine = values.reindex(frame.index.to_numpy(dtype=np.int64)).to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)       # a column nobody has: its mean is NaN
            means = np.nanmean(mine, axis=0)
        mine = np.where(np.isfinite(mine), mine, np.where(np.isfinite(means), means, 0.0))
        shuffled = np.column_stack([rng.permutation(mine[:, j]) for j in range(mine.shape[1])])
        extra = pd.DataFrame(np.column_stack([mine, shuffled]), index=frame.index,
                             columns=[*meta["candidates"], *(f"shuffled_{c}" for c in meta["candidates"])])
        out[side] = pd.concat([frame[meta["today"]].astype(float), extra], axis=1)
    return out


def today_positions(meta: dict) -> np.ndarray:
    """The positions of the line's own columns among the screen's: both fitted parts and each end's inputs."""
    k_today, k_all = len(meta["today"]), len(meta["names"]) // 2 - 1
    return np.concatenate([[0, 1], 2 + np.arange(k_today), 2 + k_all + np.arange(k_today)])


def peak_gigabytes() -> float:
    """This process's largest working set so far, in GB (Windows; NaN elsewhere)."""
    try:
        import psutil
        return psutil.Process().memory_info().peak_wset / 2 ** 30
    except Exception:
        return float("nan")


def build(args) -> int:
    cfg = load_config()
    meta, out = stored_run(args, cfg)
    within = pd.read_csv(out / "within.csv").set_index("season")
    chosen = meta["seasons"] if not args.seasons else [int(s) for s in args.seasons.split(",")]
    seasons = [season for season in chosen if not (out / f"season_{season}.npz").exists()]
    if not seasons:
        print(f"every season of {chosen[0]}-{chosen[-1]} is built already")
        return 0
    shrink = replace(TEST.shrink, folds_tag=meta["folds"])
    folds, where = step4_folds(cfg, shrink)
    saved_all = load_models(resolve(cfg, "outputs"), meta["models"], seasons=seasons)   # ~2 GB for all thirty
    check_models(saved_all.get("meta", {}))
    setting = fold_settings(saved_all.get("meta", {}))
    targets = setting.targets
    designs = DesignCache(cfg, keep=1)
    line_dir = grams_directory(cfg, meta["line"])
    today_at = today_positions(meta)
    started = time.time()
    for season in seasons:
        path = out / f"season_{season}.npz"
        begun = time.time()
        stints = season_lineup_rows(cfg, season)
        whole = {target: designs.season(season, target) for target in dict.fromkeys(("pts", *targets.distinct()))}
        row = within.loc[season]
        shared = RatingSeason(cfg, whole, design_blocks(whole["pts"])[0],
                              tuple(float(row[column]) for column in WITHIN_COLUMNS), setting.ridge.penalty, targets)
        saved = season_models(saved_all, season)
        rng = np.random.default_rng(season)
        total, count = None, 0
        for number, fold in enumerate(f for f in folds if f.season == season):
            directory = where[fold.stem]
            inputs, gap, fit_stints, _ = fold_inputs(fold, directory, stints, saved, meta["scale"], meta["inputs"],
                                                     cfg=cfg)
            if not gap < PRIOR_TOLERANCE:
                raise SystemExit(f"{fold.stem}: the boosters of {meta['models']} give priors {gap:.1e} from the fold's")
            fit_ids, _ = fold_games(directory, fold)
            fit = fit_designs(season, cfg, whole, fit_ids)
            if number == 0:
                ridge_gap = check_fit_designs(fold, fit, shared.penalty, targets)
                if not ridge_gap < RIDGE_TOLERANCE:
                    raise SystemExit(f"{fold.stem}: step 3 refitted here misses the fold's ratings by {ridge_gap:.1e}")
            inputs = with_candidates(inputs, meta, candidate_values(fold_players(directory, fold.stem), meta, season),
                                     rng)
            sums = input_rating_sums(fold, directory, inputs, fit_stints, fit, shared)
            total = sums if total is None else total + sums
            count += 1
        line = read_rating_sums(rating_sums_path(line_dir, season))
        gap_q = np.max(np.abs(total.Q[np.ix_(today_at, today_at)] - line.Q)) / np.max(np.abs(line.Q))
        gap_c = np.max(np.abs(total.c[today_at] - line.c)) / np.max(np.abs(line.c))
        gap_y = abs(total.yy - line.yy) / line.yy
        np.savez(path, Q=total.Q, c=total.c, yy=total.yy, sw=total.sw, gap=max(gap_q, gap_c, gap_y), folds=count,
                 seconds=time.time() - begun)
        print(f"{season}: {count} folds; the line's columns against {meta['line']}'s sums, largest relative gap Q "
              f"{gap_q:.1e}, c {gap_c:.1e}, yy {gap_y:.1e} ({time.time() - begun:.0f}s this season, "
              f"{time.time() - started:.0f}s in all, peak memory {peak_gigabytes():.1f} GB)", flush=True)
    return 0


# ------------------------------------------------------------------------------------------- read
def load_sums(cfg: dict, meta: dict, out: Path, allow_partial: bool) -> dict:
    """{season: the screen's RatingSums}.  With `allow_partial` (a test), a season not built yet reads the line's own
    sums with every candidate at 0, so its changes are 0."""
    today_at = today_positions(meta)
    size = len(meta["names"])
    sums = {}
    for season in meta["seasons"]:
        path = out / f"season_{season}.npz"
        if path.exists():
            with np.load(path) as data:
                if not float(data["gap"]) < GAP_TOLERANCE:
                    raise SystemExit(f"{season}: the line's columns miss its own sums by {float(data['gap']):.1e}")
                sums[season] = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]),
                                                      sw=float(data["sw"]))
            continue
        if not allow_partial:
            raise SystemExit(f"{season} is not built yet: `build` it, or read with --allow-partial for a test")
        line = read_rating_sums(rating_sums_path(grams_directory(cfg, meta["line"]), season))
        q, c = np.zeros((size, size)), np.zeros(size)
        q[np.ix_(today_at, today_at)] = line.Q
        c[today_at] = line.c
        sums[season] = rating_line.RatingSums(Q=q, c=c, yy=line.yy, sw=line.sw)
    return sums


def line_errors(cfg: dict, tag: str, inputs: list, seasons: list) -> tuple[np.ndarray, dict]:
    """(each rated season's within-season test error of the line `tag` on its own sums, the sums), by the package's
    functions: the training seasons and their weights of second_prior.season_coefficients, every weight
    (rating_line.every_weight) less second_prior.missing_columns."""
    directory = grams_directory(cfg, tag)
    grams = {season: read_rating_sums(rating_sums_path(directory, season)) for season in seasons}
    key = input_set_of(inputs)
    out = []
    for rated in seasons:
        train = second_prior._line_seasons(grams, rated, set(seasons), EXCLUDE_NEAR, 0)
        weights = rating_line.every_weight(second_prior._line_parts(grams, rated, train, HALF_LIFE), PENALTY,
                                           second_prior.missing_columns(grams, rated, key))
        out.append(grams[rated].error(weights))
    return np.array(out), grams


class Screen:
    """Every rated season's within-season test error for any list of the screen's columns."""

    def __init__(self, meta: dict, sums: dict):
        self.names = meta["names"]
        self.at = {name: i for i, name in enumerate(self.names)}
        self.seasons = sorted(sums)
        self.sums = sums
        self.train = {}
        for rated in self.seasons:
            parts = [sums[other].scaled(second_prior.season_weight(other, rated, HALF_LIFE))
                     for other in self.seasons if abs(other - rated) > EXCLUDE_NEAR]
            self.train[rated] = sum(parts[1:], parts[0])
        # what each rated season leaves out of its solve: the line's matchup inputs as second_prior.missing_columns
        # leaves them out (judged on the defense end), and every candidate column without spread in its own sums
        added = [f"{end}:{kind}{name}" for end in "OD" for kind in ("", "shuffled_") for name in meta["candidates"]]
        self.missing = {}
        for season in self.seasons:
            own, left = sums[season], set()
            for name in second_prior.MATCHUP_DEFENCE:
                if name in meta["today"] and own.Q[self.at[f"D:{name}"], self.at[f"D:{name}"]] <= \
                        rating_line.NO_SPREAD * own.sw:
                    left |= {self.at[f"O:{name}"], self.at[f"D:{name}"]}
            left |= {self.at[name] for name in added
                     if own.Q[self.at[name], self.at[name]] <= rating_line.NO_SPREAD * own.sw}
            self.missing[season] = left

    def has(self, name: str, season: int) -> bool:
        return self.at[name] not in self.missing[season]

    def errors(self, columns: list) -> np.ndarray:
        chosen = [self.at[name] for name in columns]
        out = []
        for rated in self.seasons:
            at = np.array([j for j in chosen if j not in self.missing[rated]])
            w = rating_line._solve(self.train[rated], at, PENALTY)
            own = self.sums[rated]
            out.append((own.yy - 2.0 * w @ own.c[at] + w @ own.Q[np.ix_(at, at)] @ w) / own.sw)
        return np.array(out)


def additions(meta: dict) -> list:
    """(label, family, candidates): each family whole, then each of its columns alone."""
    families = (("play-by-play counts", meta["pbp"]), ("hustle", meta["hustle"]), ("estimate", meta["estimate"]))
    out = [(f"{family}: all {len(names)}", family, list(names)) for family, names in families]
    for family, names in families:
        out += [(name, family, [name]) for name in names]
    return out


def both_ends(names: list, shuffled: bool = False) -> list:
    kind = "shuffled_" if shuffled else ""
    return [f"{end}:{kind}{name}" for end in "OD" for name in names]


def spread(values: np.ndarray) -> float:
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan")


def share_back(change: float, cost: float) -> float:
    return float(-change / cost) if abs(cost) > 1e-12 else float("nan")


def coverage(screen: Screen, meta: dict) -> pd.DataFrame:
    """Each candidate's first and last rated season with spread, and how many seasons have it."""
    rows = []
    for name in meta["candidates"]:
        have = [season for season in screen.seasons if screen.has(f"D:{name}", season)]
        rows.append(dict(candidate=name, first=min(have) if have else None, last=max(have) if have else None,
                         seasons=len(have)))
    return pd.DataFrame(rows)


def read(args) -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    cfg = load_config()
    meta, out = stored_run(args, cfg)
    screen = Screen(meta, load_sums(cfg, meta, out, args.allow_partial))
    seasons = np.array(screen.seasons)
    base = ["O:fitted", "D:fitted", *(f"O:{name}" for name in meta["today"]), *(f"D:{name}" for name in meta["today"])]
    base_error = screen.errors(base)
    line_error, line_sums = line_errors(cfg, meta["line"], meta["today"], screen.seasons)
    gap = float(np.max(np.abs(base_error - line_error)) / np.mean(np.abs(line_error)))
    if not gap < ERROR_TOLERANCE:
        raise SystemExit(f"the screen's line misses {meta['line']}'s own errors by {gap:.1e} of their mean")
    body_error, body_sums = line_errors(cfg, meta["body_line"], meta["body_inputs"], screen.seasons)
    for season in screen.seasons:
        if abs(body_sums[season].yy - line_sums[season].yy) > 1e-9 * line_sums[season].yy:
            raise SystemExit(f"{season}: {meta['body_line']}'s sums are not on {meta['line']}'s held-back stints")
    cost = line_error - body_error           # both lines' own errors by the package's functions

    built = [season for season in screen.seasons if (out / f"season_{season}.npz").exists()]
    print(f"the line {meta['line']} against its own errors: largest gap {gap:.1e} of their mean; seasons built "
          f"{len(built)} of {len(seasons)}{'' if len(built) == len(seasons) else ': ' + str(built)}")
    print(f"the cost, {meta['line']} less {meta['body_line']} on the within-season test (above 0: the line without "
          "height and weight is worse):")
    for era, first, last in ERAS:
        at = (seasons >= first) & (seasons <= last)
        print(f"  {era}: {cost[at].mean():+.4f}, standard error {spread(cost[at]):.4f}, seasons worse "
              f"{int((cost[at] > 0).sum())} of {int(at.sum())}")
    reach = coverage(screen, meta)
    for family, names in (("play-by-play counts", meta["pbp"]), ("hustle", meta["hustle"]),
                          ("estimate", meta["estimate"])):
        part = reach[reach.candidate.isin(names)]
        narrow = part[part.seasons < part.seasons.max()]
        print(f"  {family}: rated seasons with it {part['first'].min()}-{part['last'].max()}"
              + ("" if narrow.empty else "; " + ", ".join(f"{r.candidate} {r.first}-{r.last}"
                                                          for r in narrow.itertuples())))

    rows, by_season = [], []
    for label, family, names in additions(meta):
        real = screen.errors([*base, *both_ends(names)]) - base_error
        null = screen.errors([*base, *both_ends(names, shuffled=True)]) - base_error
        has = np.array([any(screen.has(f"D:{name}", season) for name in names) for season in screen.seasons])
        for era, first, last in ERAS:
            at = (seasons >= first) & (seasons <= last)
            paired = real[at] - null[at]
            rows.append(dict(
                addition=label, family=family, columns_an_end=len(names), era=era, seasons=int(at.sum()),
                seasons_with_it=int(has[at].sum()), change=real[at].mean(), standard_error=spread(real[at]),
                seasons_better=int((real[at] < 0).sum()), shuffled_change=null[at].mean(),
                shuffled_standard_error=spread(null[at]), shuffled_seasons_better=int((null[at] < 0).sum()),
                change_less_shuffled=paired.mean(), change_less_shuffled_standard_error=spread(paired),
                cost=cost[at].mean(), share_of_cost_back=share_back(real[at].mean(), cost[at].mean()),
                shuffled_share_of_cost_back=share_back(null[at].mean(), cost[at].mean())))
        by_season += [dict(addition=label, family=family, season=int(season), change=a, shuffled_change=b, cost=c,
                           line_error=e, has_it=bool(h))
                      for season, a, b, c, e, h in zip(seasons, real, null, cost, base_error, has)]
    table = pd.DataFrame(rows)
    table.to_csv(out / "screen.csv", index=False)
    pd.DataFrame(by_season).to_csv(out / "screen_seasons.csv", index=False)

    wide = table.pivot(index="addition", columns="era", values="change")[[era for era, _, _ in ERAS]]
    every = table[table.era == "all 30"].set_index("addition")
    recent = table[table.era == "2017-2026"].set_index("addition")
    wide["se, all 30"] = every.standard_error
    wide["better of 30"] = every.seasons_better
    wide["shuffled, all 30"] = every.shuffled_change
    wide["less shuffled, all 30"] = every.change_less_shuffled
    wide["share back, all 30"] = every.share_of_cost_back
    wide["share back, 2017-2026"] = recent.share_of_cost_back
    order = [label for label, _, _ in additions(meta)]
    groups, singles = order[:3], sorted(order[3:], key=lambda label: wide.loc[label, "all 30"])
    print("\nEach addition on both ends beside the line, minus the line, on the within-season test; below 0 is better.  "
          "\"share back\" is -change / cost on the era's means.")
    print(wide.loc[groups + singles].round(4).to_string())
    print(f"\nwrote {out / 'screen.csv'} and {out / 'screen_seasons.csv'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("prepare", "build", "read"))
    parser.add_argument("--models", default=None)
    parser.add_argument("--folds", default=None)
    parser.add_argument("--line", default=None)
    parser.add_argument("--inputs", default=None)
    parser.add_argument("--body-line", dest="body_line", default=None)
    parser.add_argument("--tag", default=TAG, help="the folder under outputs/direct/")
    parser.add_argument("--seasons", default="", help="build: these seasons only, e.g. 2001,2019")
    parser.add_argument("--allow-partial", action="store_true",
                        help="read: a season not built reads the line's own sums with the candidates at 0 (a test)")
    args = parser.parse_args()
    wd.low_priority()
    return {"prepare": prepare, "build": build, "read": read}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
