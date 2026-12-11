"""`openrapm early-columns`: the sums the early columns' weights are fitted on (early_columns.py), from folds that
rate each season from its season so far.

    openrapm early-columns --folds TAG[,TAG] --tag TAG [--line est151a_line] [--seasons 1997-2026]

Box Adj's line is fitted on folds that rate a season from three quarters of its games (`openrapm second-prior --target
rating`).  The early columns are fitted beside it on folds that rate a season from less: `--folds` names fold sets of
`openrapm folds --cut SHARE`, one fold a season, the season rated from its games through the day SHARE of its regular
season had been played and scored on the rest.  They must be rated by the boosters the line itself was fitted on
(the `models` of the line's run.json) and with the prior scales a season in progress has (`--hold-prior-scale`,
`--blend-through`, `--blend-from`), since that is the rating the weights will be read on.

For every season and fold set, by the code that writes the line's own sums (commands/second_prior.py):

    1. Every player's line inputs from the fold's fit games, the boosters told the share of a season the fold told
       them (its `rated_share`).  His box-score prior from their answers must equal the one the fold stored to 1e-9.
    2. One more column on each end after the line's inputs, his missed-games gap in the fit games
       (early_columns.missed_games_gap).
    3. Step 3 refitted on the fit games at the prior scales the fold stored must give back the fold's ratings to 0.01
       (a quarter of a season refits to 0.0014 in 1998, past the 0.001 a whole-season fold is held to).
    4. The fold's rating_line.RatingSums over the two fitted parts and those columns, at the season's within layer of
       step 4 from the line's own folds, the layer the line was fitted at.

Writes outputs/early_columns/<TAG>/ (data/second_prior_files.py): sums_<folds>_<season>.npz, each with the share of
the season the fold was rated from, within.csv and run.json.  A file already written is skipped, so a stopped run
resumes where it stopped.

Example: `openrapm early-columns --folds est151a_cut10_held,est151a_cut25_held,est151a_cut50_held --tag est151a_so_far`
reads each season of 1997-2026 rated from its first tenth, quarter and half; `openrapm build --early-columns
est151a_so_far` then rates a season in progress with the early columns on.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .. import early_columns, prior_shrink, second_prior
from ..data.config import resolve
from ..data.designs import DesignCache
from ..data.panel import fit_designs
from ..data.second_prior_files import early_directory, early_sums_path, line_setup, write_early_sums, write_run
from ..data.within_folds import fold_games, load_folds
from ..rapm import design_blocks
from ..settings import TEST
from .build import season_lineup_rows, step4_folds, within_layer_multipliers
from .second_prior import (
    PRIOR_TOLERANCE,
    RatingSeason,
    check_fit_designs,
    fold_inputs,
    input_rating_sums,
)
from .within_season import check_models, fold_settings, load_models, season_models

SIDES = ("O", "D")
SO_FAR_RIDGE_TOLERANCE = 1e-2   # step 3 refitted on a season so far against the ratings its fold stored (step 3 above)


def season_so_far_fold(directory: Path, season: int):
    """(the one fold of `season` in a `--cut` fold set, the share of the season it was rated from, the share its
    boosters were told)."""
    folds = [fold for fold in load_folds(directory, (season, season), splits=("date",)) if fold.season == season]
    if len(folds) != 1:
        raise SystemExit(f"{directory} holds {len(folds)} season-so-far folds of {season}; `openrapm folds --cut` "
                         "writes one a season")
    summary = json.loads((Path(directory) / f"fold_{folds[0].stem}.json").read_text(encoding="utf-8"))["summary"]
    return folds[0], float(summary["season_share"]), float(summary["rated_share"])


def fold_early_sums(fold, directory: Path, told: float, stints: pd.DataFrame, saved: dict, season: RatingSeason,
                    scale: dict | None, input_set: str):
    """One season-so-far fold: (its rating_line.RatingSums over each end's line inputs and gap, the prior check's
    largest gap, the ridge check's)."""
    inputs, gap, fit_stints, _ = fold_inputs(fold, directory, stints, saved, scale, input_set, told, season.cfg)
    if not gap < PRIOR_TOLERANCE:
        raise SystemExit(f"{fold.stem} in {directory.name}: the boosters give priors {gap:.1e} from the fold's own; "
                         "these folds were rated with other boosters than the line's")
    inputs = {side: early_columns.with_gap(frame, fit_stints, side) for side, frame in inputs.items()}
    fit_ids, _ = fold_games(directory, fold)
    designs = fit_designs(fold.season, season.cfg, season.whole, fit_ids)
    ridge_gap = check_fit_designs(fold, designs, season.penalty, season.targets, stored_scales=True)
    if not ridge_gap < SO_FAR_RIDGE_TOLERANCE:
        raise SystemExit(f"{fold.stem} in {directory.name}: step 3 refitted here misses the fold's ratings by "
                         f"{ridge_gap:.1e}")
    return input_rating_sums(fold, directory, inputs, fit_stints, designs, season), gap, ridge_gap


def line_within_layer(cfg: dict, out_dir: Path, folds_tag: str) -> pd.DataFrame:
    """season -> the within layer of step 4 the line was fitted at, from its own folds at the test setting
    (commands/second_prior.py), kept in within.csv so a resumed run reads it back."""
    path = out_dir / "within.csv"
    if path.exists():
        return pd.read_csv(path).set_index("season")
    shrink = replace(TEST.shrink, folds_tag=folds_tag)
    folds, where = step4_folds(cfg, shrink)
    within = within_layer_multipliers(cfg, sorted({fold.season for fold in folds}), folds, where, shrink)
    within.to_csv(path, index=False)
    return within.set_index("season")


def run_early_columns(cfg: dict, folds_tags: list, tag: str, line: str, inputs: str, seasons=None, argv=()) -> int:
    """`openrapm early-columns`: every season's sums on each fold set, then run.json (the module docstring)."""
    started = time.time()
    record = line_setup(cfg, line, second_prior.INPUT_SETS[inputs])
    if record.get("target") != "rating":
        raise SystemExit(f"outputs/second_prior/{line} was fitted on lineup swaps; the early columns stand beside a "
                         "line fitted on the rating (`openrapm second-prior --target rating`)")
    out_dir = early_directory(cfg, tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_all = load_models(resolve(cfg, "outputs"), record["models"])
    check_models(saved_all.get("meta", {}))
    fold_setting = fold_settings(saved_all.get("meta", {}))
    within = line_within_layer(cfg, out_dir, record["folds"])
    chosen = [int(season) for season in within.index if seasons is None or int(season) in set(seasons)]
    print(f"early columns: season-so-far folds {', '.join(folds_tags)}, beside the line {line} (boosters "
          f"{record['models']}); seasons {chosen[0]}-{chosen[-1]}; writing {out_dir}", flush=True)
    designs = DesignCache(cfg, keep=1)
    targets = fold_setting.targets
    for season in chosen:
        missing = [name for name in folds_tags if not early_sums_path(out_dir, name, season).exists()]
        if not missing:
            continue
        saved = season_models(saved_all, season)
        stints = season_lineup_rows(cfg, season)
        whole = {target: designs.season(season, target) for target in dict.fromkeys(("pts", *targets.distinct()))}
        row = within.loc[season]
        shared = RatingSeason(cfg, whole, design_blocks(whole["pts"])[0],
                              tuple(float(row[column]) for column in prior_shrink.WITHIN_COLUMNS),
                              fold_setting.ridge.penalty, targets)
        for name in missing:
            directory = resolve(cfg, "within") / name
            fold, share, told = season_so_far_fold(directory, season)
            sums, gap, ridge_gap = fold_early_sums(fold, directory, told, stints, saved, shared,
                                                   record.get("type_scale"), inputs)
            write_early_sums(early_sums_path(out_dir, name, season), sums, share)
            print(f"  {season} {name}: {share:.1%} of the season; priors within {gap:.1e} of the fold's, step 3 "
                  f"refitted within {ridge_gap:.1e} ({time.time() - started:.0f}s)", flush=True)
    write_run(out_dir, dict(argv=list(argv), line=line, models=record["models"], folds=list(folds_tags),
                            line_folds=record["folds"], seasons=chosen, inputs=second_prior.INPUT_SETS[inputs],
                            gap=early_columns.GAP, full_share=early_columns.FULL_SHARE,
                            targets=[targets.offence, targets.defence], prior_check=PRIOR_TOLERANCE,
                            ridge_check=SO_FAR_RIDGE_TOLERANCE))
    print(f"wrote {out_dir} ({time.time() - started:.0f}s)", flush=True)
    return 0
