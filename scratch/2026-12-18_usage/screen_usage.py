"""Read-only: usage as a Box Adj input, at each passer's share x of an assisted make, scored on the within-season test
by the package's own code (the owner, 2026-12-18: usage is x AST + (1 - x) assisted FGM + unassisted FGA + play-ending
free-throw trips + TOV; "develop some test that is predictive if only indirectly, to get x").  After
scratch/2026-12-10_no_body/screen150.py.  A screen that ranks; it decides nothing.

Words used below
    the line        Box Adj's straight line fitted on the within-season test (rating_line.py): `--line`, on the inputs
                    `--inputs`, fitted on the folds `--folds` rated with the saved boosters `--models`; the incumbent's
    fold            three quarters of a season's games rated (the fit games), the quarter held back scored; 12 a season
    shuffled copy   a candidate moved among the fold's players at random, each column and end by its own permutation

The candidates, one number per player, each rebuilt from the fold's fit games alone, from the stints parsed with the
usage counters (`--stints`, data/stints since 2026-12-18):
    usage_x<xxx>    usage with four average teammates (openrapm/usage.py), the five-way fit of who used each play on
                    the fit games' stints, plays counted by usage.credit_counts at each x of `--xs`, by default
                    0, 0.25, 0.5, 0.75, 1; tag usage_screen_grid has 0 to 1 by 0.05
    raw_x<xxx>      his raw share at the same x: his plays over his team's plays while he is on the floor
A player the fit games never saw on offense stands at the end's mean, as screen150.py fills them.  The line moves every
input so each team's possession-weighted total is 0 (rating_line.team_free), so a team's level, which one season of
usage cannot pin, does not reach the screen.

Each fold's share of the test's normal equations (commands.second_prior.input_rating_sums) is taken over the line's
inputs followed by every candidate and its shuffled copy, on both ends.  The first 2 + 2 x K columns must give back the
line's own sums: `build` checks it every season and `read` refuses a season whose largest relative gap is 1e-9 or more.

`read` solves each line for every rated season on the seasons more than one from it, each counted
second_prior.season_weight(other, rated, 8), at the line's penalty, and scores it on the rated season's own sums.  For
each candidate on both ends, on the offense end alone and on the defense end alone, and its shuffled copy: the change in the test's error against
the line by era and over all 30, its standard error over seasons and the seasons better.  Below 0 is better.

    .venv/Scripts/python -I scratch/2026-12-18_usage/screen_usage.py prepare
    .venv/Scripts/python -I scratch/2026-12-18_usage/screen_usage.py build [--seasons 2001,2019]
    .venv/Scripts/python -I scratch/2026-12-18_usage/screen_usage.py read

Writes outputs/direct/<tag>/: names.json, within.csv, season_<season>.npz, screen.csv, screen_seasons.csv.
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

from openrapm import rating_line, second_prior, usage
from openrapm.commands.build import season_lineup_rows, step4_folds
from openrapm.commands.early_columns import line_within_layer
from openrapm.commands.second_prior import (
    PRIOR_TOLERANCE,
    RIDGE_TOLERANCE,
    RatingSeason,
    check_fit_designs,
    fold_inputs,
    input_rating_sums,
)
from openrapm.commands.within_season import check_models, fold_settings, load_models, season_models
from openrapm.data.config import load_config, resolve, resolve_path
from openrapm.data.designs import DesignCache
from openrapm.data.panel import fit_designs
from openrapm.data.second_prior_files import grams_directory, line_setup, rating_sums_path, read_rating_sums
from openrapm.data.within_folds import fold_games
from openrapm.prior_shrink import WITHIN_COLUMNS
from openrapm.rapm import design_blocks
from openrapm.settings import TEST

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-08_wing_defense"))
import wd  # noqa: E402  (low_priority)

sys.stdout.reconfigure(encoding="utf-8")
DEFAULTS = dict(models="oncourt150_base", folds="est151a_base_early,est151a_base_within", line="est151a_line",
                inputs="context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred",
                stints="data/stints", xs="0,0.25,0.5,0.75,1")
TAG = "usage_screen"
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all 30", 1997, 2026))
EXCLUDE_NEAR = 1
PENALTY = TEST.prior.second_prior_penalty
HALF_LIFE = TEST.prior.second_prior_halflife
GAP_TOLERANCE = 1e-9
ERROR_TOLERANCE = 1e-8


def x_label(x: float) -> str:
    return f"x{int(round(x * 100)):03d}"


def x_values(xs) -> list:
    """The grid of x: "0,0.25,0.5" or a list; each between 0 and 1."""
    values = [float(x) for x in (xs.split(",") if isinstance(xs, str) else xs)]
    if any(not 0.0 <= x <= 1.0 for x in values) or len(set(map(x_label, values))) != len(values):
        raise SystemExit(f"x is the passer's share, each between 0 and 1 and none repeated: {xs}")
    return values


def candidates_of(xs: list) -> list:
    return [*(f"usage_{x_label(x)}" for x in xs), *(f"raw_{x_label(x)}" for x in xs)]


def out_dir(cfg: dict, tag: str) -> Path:
    return resolve(cfg, "outputs") / "direct" / tag


def chosen_settings(args, stored: dict | None = None) -> dict:
    out = {}
    for key, default in DEFAULTS.items():
        given = getattr(args, key, None)
        if stored is not None:
            if given is not None and given != stored[key]:
                raise SystemExit(f"--{key} {given} differs from this folder's {stored[key]}: use another --tag")
            out[key] = stored[key]
        else:
            out[key] = default if given is None else given
    return out


def stored_run(args, cfg: dict) -> tuple[dict, Path]:
    out = out_dir(cfg, args.tag)
    path = out / "names.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: run `prepare` first")
    meta = json.loads(path.read_text(encoding="utf-8"))
    chosen_settings(args, meta)
    return meta, out


def input_set_of(names: list) -> str:
    for key, value in second_prior.INPUT_SETS.items():
        if list(value) == list(names):
            return key
    raise SystemExit(f"no second_prior.INPUT_SETS list is {names}")


def prepare(args) -> int:
    cfg = load_config()
    out = out_dir(cfg, args.tag)
    previous = json.loads((out / "names.json").read_text(encoding="utf-8")) if (out / "names.json").exists() else None
    settings = chosen_settings(args, previous) if previous is not None else chosen_settings(args)
    out.mkdir(parents=True, exist_ok=True)
    today = list(second_prior.INPUT_SETS[settings["inputs"]])
    record = line_setup(cfg, settings["line"], today)
    if record.get("target") != "rating" or record.get("models") != settings["models"] \
            or record.get("folds") != settings["folds"]:
        raise SystemExit(f"outputs/second_prior/{settings['line']} is not a line fitted on the rating with the boosters "
                         f"{settings['models']} on the folds {settings['folds']}")
    rated = [int(season) for season in record["seasons"]]
    missing = [season for season in rated
               if not (resolve_path(cfg, settings["stints"]) / f"{season}_RS.parquet").exists()]
    if missing:
        raise SystemExit(f"{settings['stints']} lacks the seasons {missing}")
    within = line_within_layer(cfg, out, settings["folds"])
    xs = x_values(settings["xs"])
    candidates = candidates_of(xs)
    per_side = [*today, *candidates, *(f"shuffled_{c}" for c in candidates)]
    names = ["O:fitted", "D:fitted", *(f"O:{c}" for c in per_side), *(f"D:{c}" for c in per_side)]
    meta = dict(**settings, tag=args.tag, seasons=rated, names=names, today=today, candidates=candidates,
                x_values=xs, ridge=usage.RIDGE, scale=record["type_scale"])
    if previous is not None and any(out.glob("season_*.npz")) and json.loads(json.dumps(meta)) != previous:
        raise SystemExit(f"{out} holds seasons built on other columns: take them away first, or use another --tag")
    (out / "names.json").write_text(json.dumps(meta, indent=0), encoding="utf-8")
    print(f"the line {settings['line']}: {len(today)} inputs an end; folds {settings['folds']}, boosters "
          f"{settings['models']}; {len(candidates)} candidates an end, {len(names)} columns; within layer "
          f"{len(within)} seasons; wrote {out}")
    return 0


def usage_values(fit_stints: pd.DataFrame, xs: list, candidates: list) -> pd.DataFrame:
    """player_id -> every candidate, from the fit games' stints alone."""
    columns = {}
    for x in xs:
        lineup, used = usage.credit_counts(fit_stints, x)
        table = usage.fit(lineup, used).set_index("player_id")
        columns[f"usage_{x_label(x)}"] = usage.usage_with_average(table["score"], table["plays_on_floor"])
        columns[f"raw_{x_label(x)}"] = table["raw_share"]
    return pd.DataFrame(columns)[candidates]


def with_candidates(inputs: dict, meta: dict, values: pd.DataFrame, rng) -> dict:
    out = {}
    for side in ("O", "D"):
        frame = inputs[side]
        mine = values.reindex(frame.index.to_numpy(dtype=np.int64)).to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            means = np.nanmean(mine, axis=0)
        mine = np.where(np.isfinite(mine), mine, np.where(np.isfinite(means), means, 0.0))
        shuffled = np.column_stack([rng.permutation(mine[:, j]) for j in range(mine.shape[1])])
        extra = pd.DataFrame(np.column_stack([mine, shuffled]), index=frame.index,
                             columns=[*meta["candidates"], *(f"shuffled_{c}" for c in meta["candidates"])])
        out[side] = pd.concat([frame[meta["today"]].astype(float), extra], axis=1)
    return out


def today_positions(meta: dict) -> np.ndarray:
    k_today, k_all = len(meta["today"]), len(meta["names"]) // 2 - 1
    return np.concatenate([[0, 1], 2 + np.arange(k_today), 2 + k_all + np.arange(k_today)])


def build(args) -> int:
    cfg = load_config()
    meta, out = stored_run(args, cfg)
    within = pd.read_csv(out / "within.csv").set_index("season")
    chosen = meta["seasons"] if not args.seasons else [int(s) for s in args.seasons.split(",")]
    seasons = [season for season in chosen if not (out / f"season_{season}.npz").exists()]
    if not seasons:
        print("every season asked for is built already")
        return 0
    shrink = replace(TEST.shrink, folds_tag=meta["folds"])
    folds, where = step4_folds(cfg, shrink)
    saved_all = load_models(resolve(cfg, "outputs"), meta["models"], seasons=seasons)
    check_models(saved_all.get("meta", {}))
    setting = fold_settings(saved_all.get("meta", {}))
    targets = setting.targets
    designs = DesignCache(cfg, keep=1)
    line_dir = grams_directory(cfg, meta["line"])
    today_at = today_positions(meta)
    stints_dir = resolve_path(cfg, meta["stints"])
    started = time.time()
    for season in seasons:
        path = out / f"season_{season}.npz"
        begun = time.time()
        stints = season_lineup_rows(cfg, season)
        usage_stints = pd.read_parquet(stints_dir / f"{season}_RS.parquet")
        whole = {target: designs.season(season, target) for target in dict.fromkeys(("pts", *targets.distinct()))}
        row = within.loc[season]
        shared = RatingSeason(cfg, whole, design_blocks(whole["pts"])[0],
                              tuple(float(row[column]) for column in WITHIN_COLUMNS), setting.ridge.penalty, targets)
        saved = season_models(saved_all, season)
        rng = np.random.default_rng(season)
        total, count, usage_seconds = None, 0, 0.0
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
            tick = time.time()
            mine = usage_stints[usage_stints.game_id.astype(str).isin(set(map(str, fit_ids)))]
            values = usage_values(mine, meta["x_values"], meta["candidates"])
            usage_seconds += time.time() - tick
            inputs = with_candidates(inputs, meta, values, rng)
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
              f"{gap_q:.1e}, c {gap_c:.1e}, yy {gap_y:.1e}; usage fits {usage_seconds:.0f}s "
              f"({time.time() - begun:.0f}s this season, {time.time() - started:.0f}s in all)", flush=True)
    return 0


def load_sums(meta: dict, out: Path) -> dict:
    sums = {}
    for season in meta["seasons"]:
        path = out / f"season_{season}.npz"
        if not path.exists():
            raise SystemExit(f"{season} is not built yet")
        with np.load(path) as data:
            if not float(data["gap"]) < GAP_TOLERANCE:
                raise SystemExit(f"{season}: the line's columns miss its own sums by {float(data['gap']):.1e}")
            sums[season] = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))
    return sums


def line_errors(cfg: dict, tag: str, inputs: list, seasons: list) -> np.ndarray:
    directory = grams_directory(cfg, tag)
    grams = {season: read_rating_sums(rating_sums_path(directory, season)) for season in seasons}
    key = input_set_of(inputs)
    out = []
    for rated in seasons:
        train = second_prior._line_seasons(grams, rated, set(seasons), EXCLUDE_NEAR, 0)
        weights = rating_line.every_weight(second_prior._line_parts(grams, rated, train, HALF_LIFE), PENALTY,
                                           second_prior.missing_columns(grams, rated, key))
        out.append(grams[rated].error(weights))
    return np.array(out)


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

    def errors(self, columns: list) -> np.ndarray:
        chosen = [self.at[name] for name in columns]
        out = []
        for rated in self.seasons:
            at = np.array([j for j in chosen if j not in self.missing[rated]])
            w = rating_line._solve(self.train[rated], at, PENALTY)
            own = self.sums[rated]
            out.append((own.yy - 2.0 * w @ own.c[at] + w @ own.Q[np.ix_(at, at)] @ w) / own.sw)
        return np.array(out)


def spread(values: np.ndarray) -> float:
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan")


def read(args) -> int:
    pd.set_option("display.width", 250)
    cfg = load_config()
    meta, out = stored_run(args, cfg)
    screen = Screen(meta, load_sums(meta, out))
    seasons = np.array(screen.seasons)
    base = ["O:fitted", "D:fitted", *(f"O:{name}" for name in meta["today"]), *(f"D:{name}" for name in meta["today"])]
    base_error = screen.errors(base)
    line_error = line_errors(cfg, meta["line"], meta["today"], screen.seasons)
    gap = float(np.max(np.abs(base_error - line_error)) / np.mean(np.abs(line_error)))
    if not gap < ERROR_TOLERANCE:
        raise SystemExit(f"the screen's line misses {meta['line']}'s own errors by {gap:.1e} of their mean")
    print(f"the line {meta['line']} against its own errors: largest gap {gap:.1e} of their mean; 30 seasons built")
    rows, by_season = [], []
    for name in meta["candidates"]:
        for ends in ("both", "offense", "defense"):
            kinds = {"both": "OD", "offense": "O", "defense": "D"}[ends]
            real = screen.errors([*base, *(f"{e}:{name}" for e in kinds)]) - base_error
            null = screen.errors([*base, *(f"{e}:shuffled_{name}" for e in kinds)]) - base_error
            for era, first, last in ERAS:
                at = (seasons >= first) & (seasons <= last)
                rows.append(dict(candidate=name, ends=ends, era=era, change=real[at].mean(),
                                 standard_error=spread(real[at]), seasons_better=int((real[at] < 0).sum()),
                                 seasons=int(at.sum()), shuffled_change=null[at].mean(),
                                 shuffled_standard_error=spread(null[at])))
            by_season += [dict(candidate=name, ends=ends, season=int(s), change=a, shuffled_change=b, line_error=e)
                          for s, a, b, e in zip(seasons, real, null, base_error)]
    table = pd.DataFrame(rows)
    table.to_csv(out / "screen.csv", index=False)
    pd.DataFrame(by_season).to_csv(out / "screen_seasons.csv", index=False)
    for ends in ("both", "offense", "defense"):
        part = table[table.ends == ends]
        wide = part.pivot(index="candidate", columns="era", values="change")[[era for era, _, _ in ERAS]]
        every = part[part.era == "all 30"].set_index("candidate")
        wide["se, all 30"] = every.standard_error
        wide["better of 30"] = every.seasons_better
        wide["shuffled, all 30"] = every.shuffled_change
        wide["shuffled se"] = every.shuffled_standard_error
        print(f"\n{ends} end{'s' if ends == 'both' else ''}: each candidate beside the line, minus the line, on the "
              "within-season test; below 0 is better")
        print(wide.loc[meta["candidates"]].round(4).to_string())
    print(f"\nwrote {out / 'screen.csv'} and {out / 'screen_seasons.csv'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("prepare", "build", "read"))
    for key in DEFAULTS:
        parser.add_argument(f"--{key}", default=None)
    parser.add_argument("--tag", default=TAG, help="the folder under outputs/direct/")
    parser.add_argument("--seasons", default="", help="build: these seasons only, e.g. 2001,2019")
    args = parser.parse_args()
    wd.low_priority()
    return {"prepare": prepare, "build": build, "read": read}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
