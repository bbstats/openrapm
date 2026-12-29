"""The command line: `python -m openrapm <command>`, or `openrapm <command>` once the package is installed.

    openrapm data      the data the steps read: `data ingest` (raw files), `data stints`, `data events`, `data panel`
    openrapm build     every step in one run: the ratings tables after steps 3, 4 and 5, and WOSA
    openrapm rate      steps 1-3 with Box Adj for the seasons asked for: the ratings table before the shrink
    openrapm shrink    step 4 on a step-3 table: each part of every rating multiplied by what holds up
    openrapm swap      step 5 on a step-4 table: the swap adjustment, off as shipped
    openrapm folds     the within-season folds: each season rated from three quarters of its games
    openrapm errors    every rating's standard error, from the folds that hold back a tenth of a season's games
    openrapm second-prior   the sums Box Adj's line is fitted on, from the folds' held-back games
    openrapm early-columns  the sums Box Adj's early columns are fitted on, from folds of each season so far
    openrapm stat-credits   how many points per 100 each stat adds to every published rating
    openrapm site      the site's data: docs/data/ratings.json, and the Detail view's, similarity, power, bias and
                       player-season pages' files when asked
    openrapm compare   two parquet tables, value by value
    openrapm glossary  GLOSSARY.md's table of the prior's columns, written from features.py (--check only compares)

`--config FILE`, given before the command, reads another config.yaml; without it the file named by the
environment variable OPENRAPM_CONFIG is read, else the repository's own.  `openrapm <command> --help` lists each
command's options.

Every linear-algebra library (OpenMP, MKL, OpenBLAS) is held to one thread before numpy loads, so the same inputs
give the same bits on any machine: a multi-threaded library adds in another order and moves the last digits
(rebuilt on one thread in the 2026-10 cleanup, the published final table agreed to within 1.2e-12 per 100).
numpy is imported only inside the commands, after that.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from ..data.legacy_names import feature_set_name, target_name
from ..settings import (
    EARLY_COLUMN_SETS,
    PREDICTIONS,
    PRODUCT,
    ROW_LABELS,
    SECOND_PRIOR_INPUTS,
    SECOND_PRIOR_TARGETS,
    TEAM_TOTALS,
    TEST,
    UNSHRINK_LABELS,
    Settings,
)
from .console import use_utf8
from .data import add_data
from .parallel import default_jobs

THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
BOOSTER_FILE = "params/booster_params_{}.json"
SHIPPED_BOOSTER = Path(PRODUCT.prior.booster_file).stem.removeprefix("booster_params_")
SEASON_SPAN = re.compile(r"(\d+)(?:-(\d+))?")          # "2026" or "2017-2026"
SETTINGS = {"product": PRODUCT, "test": TEST}
TABLE_PREFIX = "season_ratings_"
# the shipped label un-shrink by its name in settings.UNSHRINK_LABELS
SHIPPED_UNSHRINK = next(name for name, columns in UNSHRINK_LABELS.items() if columns == PRODUCT.labels.unshrink_columns)


def pin_threads() -> None:
    """One thread for every linear-algebra library, unless the environment already names a number."""
    for variable in THREAD_VARIABLES:
        os.environ.setdefault(variable, "1")


pin_threads()


def parse_seasons(text: str) -> list[int]:
    """Seasons as typed, sorted and without repeats.

    Example: "2026" gives [2026], "2017-2019" gives [2017, 2018, 2019], "2026,2017-2018" gives [2017, 2018, 2026].
    """
    seasons: set[int] = set()
    for part in filter(None, (piece.strip() for piece in str(text).split(","))):
        span = SEASON_SPAN.fullmatch(part)
        if span is None:
            raise argparse.ArgumentTypeError(f"{text!r}: write seasons as 2026, 2017-2026 or 2017,2018")
        low, high = int(span[1]), int(span[2] or span[1])
        if low > high:
            raise argparse.ArgumentTypeError(f"{text!r}: {low} comes after {high}")
        seasons.update(range(low, high + 1))
    if not seasons:
        raise argparse.ArgumentTypeError("no season given")
    return sorted(seasons)


def parse_penalty_pair(text: str) -> tuple[float, float]:
    """Two penalties as typed, attacking then defending: both 0 (off) or both above 0.

    Example: "9000,6000" gives (9000.0, 6000.0); "0,0" gives (0.0, 0.0).
    """
    parts = [piece.strip() for piece in str(text).split(",")]
    try:
        pair = tuple(float(piece) for piece in parts)
    except ValueError:
        pair = ()
    if len(pair) != 2:
        raise argparse.ArgumentTypeError(f"{text!r}: write two penalties, attacking then defending, as 9000,6000")
    if pair != (0.0, 0.0) and min(pair) <= 0.0:
        raise argparse.ArgumentTypeError(f"{text!r}: both penalties 0 (no flags) or both above 0")
    return pair


def plain_name(flag: str, given: str, translate) -> str:
    """The name typed after `flag`, or its plain name when it is one used before 2026-10-11 (said in one line).

    Example: --defensive-target x3def_w0.25 runs points_with_expected_opponent_threes.
    """
    name = translate(given)
    if name != given:
        print(f"{flag} {given}: the name used before 2026-10-11; running {name}", flush=True)
    return name


def chosen_settings(args: argparse.Namespace) -> Settings:
    """The setting named by --setting, with the defensive target, input list, booster file, fold assignment, era
    half-life and team-season flag penalties given on the command line (each defaults to the shipped value, so a
    plain run is the setting itself).  An old target or input-list name is read as its plain one
    (data/legacy_names.py)."""
    base = SETTINGS[args.setting]
    if args.fold_assignment < 0:
        raise SystemExit("--fold-assignment is 0 (the shipped order) or a positive seed")
    if args.era_halflife < 0:
        raise SystemExit("--era-halflife is 0 (every season counts the same, shipped) or a positive number of seasons")
    if args.second_prior_halflife < 0:
        raise SystemExit("--second-prior-halflife is 0 (every season counts the same, shipped) or a positive number "
                         "of seasons")
    if args.product_share < 0:
        raise SystemExit("--product-share is 1 (the products' weights as solved, shipped) or another share, 0 or more")
    if args.bags < 0:
        raise SystemExit("--bags is 0 (one booster per side) or a positive number of bags")
    if args.bag_draw < 0:
        raise SystemExit("--bag-draw is 0 (the shipped bags) or a positive number")
    if not args.bags and (args.prediction != "folds" or args.split_per_bag or args.bag_draw):
        raise SystemExit("--prediction out_of_bag, --split-per-bag and --bag-draw need bags")
    attacking, defending = args.team_season_penalties
    return replace(base,
                   ridge=base.ridge if args.ridge_penalty is None else replace(base.ridge, penalty=args.ridge_penalty),
                   targets=replace(base.targets,
                                   offence=plain_name("--offensive-target", args.offensive_target, target_name),
                                   defence=plain_name("--defensive-target", args.defensive_target, target_name)),
                   labels=replace(base.labels, team_offense_penalty=float(attacking),
                                  team_defense_penalty=float(defending),
                                  unshrink_columns=UNSHRINK_LABELS[args.unshrink_labels]),
                   prior=replace(base.prior, feature_set=plain_name("--features", args.features, feature_set_name),
                                 booster_file=BOOSTER_FILE.format(args.booster_params),
                                 fold_assignment=args.fold_assignment, era_halflife=float(args.era_halflife),
                                 bags=int(args.bags), prediction=args.prediction,
                                 split_per_bag=bool(args.split_per_bag), bag_draw=int(args.bag_draw),
                                 row_labels=args.row_labels,
                                 part_season_shares=tuple(args.part_season_rows),
                                 second_prior=args.second_prior,
                                 second_prior_team_totals=args.second_prior_team_totals,
                                 second_prior_inputs=args.second_prior_inputs,
                                 second_prior_nearest=int(args.second_prior_nearest),
                                 second_prior_halflife=float(args.second_prior_halflife),
                                 product_share=float(args.product_share),
                                 box_first=bool(args.box_first),
                                 early_columns=args.early_columns, early_columns_set=args.early_columns_set))


def table_stem(text: str) -> str:
    """A table named on the command line, without a trailing .parquet: "x.parquet" and "x" both give "x"."""
    return text.removesuffix(".parquet")


def output_name(base: str, step: str) -> str:
    """The name a step gives its output when --name is not given, from the table it reads.

    Example: "season_ratings_trial_step3" with step "_step3" gives "trial", so `shrink` writes
    season_ratings_trial_step4.parquet and `swap` on that writes season_ratings_trial.parquet.
    """
    return table_stem(base).removeprefix(TABLE_PREFIX).removesuffix(step)


def _run_build(args: argparse.Namespace, cfg: dict) -> int:
    from .build import run_build
    settings = chosen_settings(args)
    settings = replace(settings, shrink=shrink_options(settings.shrink, args), swap=swap_options(settings.swap, args))
    return run_build(cfg, settings, args.seasons, args.name or args.setting, args.save_models, argv=args.argv,
                     with_types=args.types, replace_seasons=args.replace_seasons)


def _run_wins(args: argparse.Namespace, cfg: dict) -> int:
    from .wins import run_wins
    return run_wins(cfg, PRODUCT, args.name, args.seasons, args.rebuild_regular, args.jobs)


def _run_rate(args: argparse.Namespace, cfg: dict) -> int:
    from .build import run_rate
    return run_rate(cfg, chosen_settings(args), args.seasons, args.name or args.setting, args.save_models,
                    argv=args.argv, jobs=args.jobs)


def _run_shrink(args: argparse.Namespace, cfg: dict) -> int:
    from .build import run_shrink
    base = SETTINGS[args.setting]
    settings = replace(base, shrink=shrink_options(base.shrink, args))
    return run_shrink(cfg, settings, table_stem(args.base), args.name or output_name(args.base, "_step3"))


def _run_swap(args: argparse.Namespace, cfg: dict) -> int:
    from .build import run_swap
    base = SETTINGS[args.setting]
    settings = replace(base, shrink=shrink_options(base.shrink, args), swap=swap_options(base.swap, args))
    return run_swap(cfg, settings, table_stem(args.base), args.name or output_name(args.base, "_step4"),
                    with_types=args.types)


def _run_folds(args: argparse.Namespace, cfg: dict) -> int:
    from .within_season import folds_in_parts, run_folds
    if folds_in_parts(cfg, args.seasons, args.tag, args.jobs, args.argv):
        return 0
    return run_folds(cfg, args.models, args.base, args.seasons, args.tag, args.reproduce_only, args.pieces,
                     args.whole_season_inputs, args.whole_season_context, args.folds_per_repeat, args.repeats,
                     args.cut, args.so_far, args.hold_prior_scale, args.blend_through, args.blend_from,
                     args.in_progress, args.early_columns, args.early_columns_set)


def _run_second_prior(args: argparse.Namespace, cfg: dict) -> int:
    from .second_prior import run_second_prior
    return run_second_prior(cfg, args.models, args.folds, args.tag, args.seasons, argv=args.argv, inputs=args.inputs,
                            target=args.target)


def _run_early_columns(args: argparse.Namespace, cfg: dict) -> int:
    from .early_columns import run_early_columns
    return run_early_columns(cfg, [tag for tag in args.folds.split(",") if tag], args.tag, args.line, args.inputs,
                             args.seasons, argv=args.argv)


def _run_stat_credits(args: argparse.Namespace, cfg: dict) -> int:
    from .stat_credits import run_stat_credits
    return run_stat_credits(cfg, args.models, args.name, args.seasons)


def _run_site(args: argparse.Namespace, cfg: dict) -> int:
    from .site import run_site
    return run_site(cfg, ratings=args.ratings, out_dir=args.out_dir, built=args.built, bias=args.bias,
                    similarity=args.similarity,
                    openrapm_decomposition=args.openrapm_decomposition, power=args.power,
                    power_forecast=args.power_forecast, player_seasons=args.player_seasons)


def _run_compare(args: argparse.Namespace, cfg: dict) -> int:
    from .compare import run_compare
    return run_compare(args.a, args.b, season=args.season, ignore=args.ignore, key=args.key)


def _run_glossary(args: argparse.Namespace, cfg: dict) -> int:
    from .glossary import run_glossary
    return run_glossary(check=args.check)


def _add_setting_options(parser) -> None:
    """The options `rate` and `build` share: which setting, which seasons, the name, and the experiment hooks."""
    parser.add_argument("--setting", choices=("product", "test"), default="product",
                        help="product: the published ratings.  test: what the year-over-year test scores, so "
                             "nothing fitted for a season comes from the seasons either side of it (the labels, "
                             "the prior's training rows and Box Adj's line; in build also step 4's multipliers and "
                             "step 5's type model) (default %(default)s)")
    parser.add_argument("--seasons", type=parse_seasons, default=None,
                        help="the seasons to rate: 2026, 2017-2026 or 2017,2018 (default every season in "
                             "config.yaml)")
    parser.add_argument("--name", help="the tables are outputs/season_ratings_<NAME>_step3.parquet (rate), and also "
                                       "_step4.parquet and season_ratings_<NAME>.parquet (build); default the "
                                       "setting's name")
    parser.add_argument("--save-models", metavar="NAME",
                        help="also write every rated season's boosters to outputs/prior_models_<NAME>.pkl, which "
                             "`openrapm folds` reads")
    parser.add_argument("--defensive-target", default=PRODUCT.targets.defence,
                        help="what the defense ridge explains, per 100 possessions: "
                             "points_with_expected_opponent_threes or points_with_expected_opponent_threes_all "
                             "(the names x3def_w0.25 and x3def from before 2026-10-11 still work) "
                             "(default %(default)s)")
    parser.add_argument("--offensive-target", default=PRODUCT.targets.offence,
                        help="what the offense ridge explains, per 100 possessions: points_with_expected_free_throws, "
                             "or a defensive target's name to take the same share of the shooters' three-point luck "
                             "out of the offense (experiment 144) (default %(default)s)")
    parser.add_argument("--ridge-penalty", type=float, default=None, metavar="LAMBDA",
                        help="step 3's ridge penalty around the prior, every season and both sides; the held-back "
                             f"games of a build are rated with the build's own (default the setting's, "
                             f"{PRODUCT.ridge.penalty:,.0f})")
    parser.add_argument("--features", default=PRODUCT.prior.feature_set,
                        help="the prior's input list, a key of features.FEATURE_SETS (the old name boruta_noonc "
                             "still works) (default %(default)s)")
    parser.add_argument("--booster-params", metavar="NAME", default=SHIPPED_BOOSTER,
                        help="LightGBM settings from params/booster_params_<NAME>.json (default %(default)s)")
    parser.add_argument("--fold-assignment", type=int, default=PRODUCT.prior.fold_assignment,
                        help="0: players sorted by label and assigned to folds 0,1,2,3,4,4,3,2,1,0,...  A positive "
                             "number assigns each block of five in an order drawn with that seed; 1 is the noise "
                             "control (default %(default)s)")
    parser.add_argument("--era-halflife", type=float, default=PRODUCT.prior.era_halflife, metavar="H",
                        help="0: the prior's training rows count the same from every season.  A positive H: a row "
                             "counts half as much for every H seasons between its seasons and the rated one, beyond "
                             "the nearest season the fit may use (default %(default)s)")
    parser.add_argument("--bags", type=int, default=PRODUCT.prior.bags, metavar="K",
                        help="0: one booster per side.  K: K boosters, each on a bootstrap of the players, averaged "
                             "(default %(default)s)")
    parser.add_argument("--prediction", choices=PREDICTIONS, default=PRODUCT.prior.prediction,
                        help="folds: every bag's players split into the player folds, each answered by the booster "
                             "fitted without his fold.  out_of_bag: one booster per bag, each player answered by the "
                             "mean of the bags that did not draw him; give it about 60 bags (default %(default)s)")
    parser.add_argument("--split-per-bag", action="store_true", default=PRODUCT.prior.split_per_bag,
                        help="each bag splits its players into the player folds its own random way, in place of "
                             "--fold-assignment's one split for every bag")
    parser.add_argument("--bag-draw", type=int, default=PRODUCT.prior.bag_draw, metavar="D",
                        help="0: the shipped bags.  A positive D draws every bag's resample and seed another way, "
                             "a noise control (default %(default)s)")
    parser.add_argument("--row-labels", choices=ROW_LABELS, default=PRODUCT.prior.row_labels,
                        help="career: every training row of the prior carries the player's RAPM over every training "
                             "season.  outside: each chunk row carries his RAPM over the seasons outside its own and "
                             "the career row is dropped, so no label shares a game with its box score.  nearest: "
                             "each chunk row carries his RAPM over only the season before it and the season after "
                             "it (default %(default)s)")
    parser.add_argument("--part-season-rows", type=parse_shares, default=PRODUCT.prior.part_season_shares,
                        metavar="SHARES",
                        help="the box-score prior also trains on each training season so far at these shares of its "
                             "regular season, comma-separated, from the panel `openrapm data panel --so-far` writes; "
                             "\"\" for none, as before experiment 107 (default 0.25,0.5,0.75, as shipped)")
    parser.add_argument("--unshrink-labels", choices=tuple(UNSHRINK_LABELS), default=SHIPPED_UNSHRINK,
                        help="defense: only the defensive label is un-shrunk before the prior learns it, shipped.  "
                             "both: the offensive label too (default %(default)s)")
    parser.add_argument("--team-season-penalties", type=parse_penalty_pair, metavar="ATTACKING,DEFENDING",
                        default=(PRODUCT.labels.team_offense_penalty, PRODUCT.labels.team_defense_penalty),
                        help="step 1's team-season flags: one column per team-season on offense and one on defense, "
                             "penalised at these two values.  0,0: no flags (default 0,0)")
    parser.add_argument("--second-prior", metavar="TAG", default=PRODUCT.prior.second_prior,
                        help="Box Adj: step 3 reads the box-score prior corrected for who each player played with and "
                             "against, by the line fitted on outputs/second_prior/<TAG>/, which `openrapm "
                             "second-prior` writes.  Empty: the box-score prior itself (default %(default)s, "
                             "shipped)")
    parser.add_argument("--second-prior-team-totals", choices=TEAM_TOTALS,
                        default=PRODUCT.prior.second_prior_team_totals,
                        help="held: each team's total stays the box-score prior's and the line re-splits credit inside "
                             "the team; free: the line as it is (default %(default)s)")
    parser.add_argument("--second-prior-inputs", choices=SECOND_PRIOR_INPUTS,
                        default=PRODUCT.prior.second_prior_inputs,
                        help="what Box Adj's line reads, a key of second_prior.INPUT_SETS: "
                             "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_products_centred, "
                             "shipped, is the list below and every product of two of its inputs; "
                             "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred, "
                             "shipped until 2026-12-25, is the box-score prior on both ends, the eight context "
                             "numbers, his box rates "
                             "and role, his height and weight estimated from his play-by-play counts (a panel built "
                             "with panel_body_estimate), his team's shots by zone with him on and off the court, on "
                             "defense his offensive rebound share and close-game share, and on defense from the "
                             "matchup box scores, 2018 on, how much more his own man creates than the average "
                             "attacker he faced and the turnovers his attackers committed against him over what "
                             "their rates expect; "
                             "context_types_no_age_no_body_estimate_placebo_team_zones_defence_only_matchups_centred "
                             "is that with the two estimates shuffled among the season's players; "
                             "context_types_no_age_no_body_team_zones_defence_only_matchups_centred is it without "
                             "the estimates; context_types_no_age_team_zones_defence_only_matchups_centred is that "
                             "with his listed height and weight in their place, shipped until 2026-12-11; "
                             "context_types_no_age_team_zones_defence_only_centred is that without the two "
                             "matchup inputs; context_types_no_age_team_zones_centred is that without the rebound "
                             "share and the close-game share.  "
                             "Must match what `openrapm second-prior --inputs` fitted (default %(default)s)")
    parser.add_argument("--second-prior-nearest", type=int, default=PRODUCT.prior.second_prior_nearest, metavar="K",
                        help="0: each season's line is fitted on every season the setting allows.  K: on only the K "
                             "nearest of them, as step 4 fits its multipliers (default %(default)s)")
    parser.add_argument("--second-prior-halflife", type=float, default=PRODUCT.prior.second_prior_halflife,
                        metavar="H",
                        help="0: every season the line is fitted on counts the same.  A positive H: a season counts "
                             "half as much for every H seasons between it and the rated one (default %(default)s)")
    parser.add_argument("--product-share", type=float, default=PRODUCT.prior.product_share, metavar="S",
                        help="the share of their solved weights the products of two inputs keep in Box Adj's line, "
                             "every other weight as solved (default %(default)s, shipped)")
    parser.add_argument("--box-first", action=argparse.BooleanOptionalAction, default=PRODUCT.prior.box_first,
                        help="the Detail view's Box score column from his own stats' weights learned alone, Box Adj "
                             "the rest of the same prior; no rating moves (default %(default)s)")
    parser.add_argument("--early-columns", metavar="TAG", default=PRODUCT.prior.early_columns,
                        help="Box Adj early in a season: a season in progress short of three quarters of its games is "
                             "rated on its line plus the early columns, their weights fitted on "
                             "outputs/early_columns/<TAG>/, which `openrapm early-columns` writes.  Empty: off, the "
                             "line alone (default %(default)s, shipped)")
    parser.add_argument("--early-columns-set", choices=EARLY_COLUMN_SETS, default=PRODUCT.prior.early_columns_set,
                        help="which early columns, a key of early_columns.SETS: twos_and_missed_games, the offense's "
                             "made and missed twos and its missed-games gap; twos, the two-point columns alone; "
                             "missed_games, the gap alone (default %(default)s)")


def _add_folds_tag(parser) -> None:
    parser.add_argument("--folds", metavar="TAG", default=PRODUCT.shrink.folds_tag,
                        help="the within-season folds the multipliers are fitted on, outputs/within/<TAG>/; several "
                             "folders comma-separated (default %(default)s)")
    parser.add_argument("--fold-seasons", type=parse_span, default=PRODUCT.shrink.fold_seasons, metavar="FIRST-LAST",
                        help="the fold seasons read (default %(default)s)")
    parser.add_argument("--nearest", type=int, default=PRODUCT.shrink.nearest, metavar="K",
                        help="fit each season's multipliers on only the K fold seasons nearest it; 0: every fold "
                             "season the rule allows (default %(default)s)")
    parser.add_argument("--free-games-part", action=argparse.BooleanOptionalAction,
                        default=PRODUCT.shrink.free_games_part,
                        help="also multiply the games' part by a factor fitted beside the prior's (shipped since "
                             "experiment 65; --no-free-games-part holds it at 1)")
    parser.add_argument("--extrapolate-folds", metavar="TAG", default=PRODUCT.shrink.extrapolate_folds_tag,
                        help="a second fold folder holding back a smaller share of each season's games: each "
                             "multiplier is read off the line through the two sizes at nothing held back; "
                             "--extrapolate-folds= fits on --folds alone (default %(default)s)")
    parser.add_argument("--within-team-layer", action=argparse.BooleanOptionalAction,
                        default=PRODUCT.shrink.within_team_layer,
                        help="two layers: each player's deviation from his team's mean gets multipliers of its own, "
                             "fitted on the held-back stints within games (shipped since experiment 106; "
                             "--no-within-team-layer is one layer)")
    parser.add_argument("--within-nearest", type=int, default=PRODUCT.shrink.within_nearest, metavar="K",
                        help="fit the within layer's multipliers on the K fold seasons nearest each season; 0: every "
                             "fold season the rule allows; not given: --nearest's count, as shipped (experiment 123)")
    parser.add_argument("--within-factors", type=parse_within_factors, default=PRODUCT.shrink.within_factors,
                        metavar="OFFENCE,DEFENCE",
                        help="the within layer's multipliers times these (default "
                             f"{PRODUCT.shrink.within_factors[0]:g},{PRODUCT.shrink.within_factors[1]:g})")
    parser.add_argument("--defence-factor", type=parse_defence_factors, default=PRODUCT.shrink.defence_factors,
                        metavar="K[,FIRST:K...]",
                        help="multiply both defensive multipliers by K: one factor for every season, or one by era, "
                             "each from its first season on: 0.89,2017:0.84 is 0.89 before 2017 and 0.84 from 2017 "
                             f"(default {format_defence_factors(PRODUCT.shrink.defence_factors)})")


def parse_within_factors(text) -> tuple:
    """"0.75,1.0" -> (0.75, 1.0): the within layer's factors, offense then defense."""
    if isinstance(text, tuple):
        return text
    parts = [float(part) for part in str(text).split(",") if part.strip()]
    if len(parts) != 2 or min(parts) <= 0:
        raise argparse.ArgumentTypeError("--within-factors takes two positive numbers, offence then defence: 0.75,1.0")
    return tuple(parts)


def parse_defence_factors(text) -> tuple:
    """"0.866" -> ((0, 0.866),), every season; "0.89,2017:0.84" -> ((0, 0.89), (2017, 0.84)); a tuple passes
    through."""
    if isinstance(text, tuple):
        return text
    pairs = []
    for i, part in enumerate(str(text).split(",")):
        first, colon, factor = part.strip().rpartition(":")
        try:
            pairs.append((int(first) if colon else 0, float(factor)))
        except ValueError:
            pairs = []
            break
        if bool(colon) != (i > 0):
            pairs = []
            break
    firsts = [first for first, _ in pairs]
    if not pairs or firsts != sorted(set(firsts)) or any(factor <= 0 for _, factor in pairs):
        raise argparse.ArgumentTypeError(f"{text!r}: write one factor, 0.866, or one by era with its first season "
                                         "after the first, 0.89,2017:0.84, seasons rising and factors above 0")
    return tuple(pairs)


def format_defence_factors(factors: tuple) -> str:
    """((0, 0.89), (2017, 0.84)) -> "0.89,2017:0.84", the form --defence-factor reads."""
    return ",".join([f"{factors[0][1]:g}"] + [f"{first}:{factor:g}" for first, factor in factors[1:]])


def parse_share(text) -> float:
    """A share of the regular season strictly between 0 and 1: "0.25" gives 0.25."""
    try:
        share = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0.0 < share < 1.0:
        raise argparse.ArgumentTypeError(f"{text} is not a share between 0 and 1")
    return share


def parse_shares(text) -> tuple:
    """Shares of the regular season, comma-separated, each strictly between 0 and 1: "0.25,0.5" gives (0.25, 0.5);
    "" gives ()."""
    return tuple(sorted({parse_share(part) for part in str(text).split(",") if part.strip()}))


def parse_span(text) -> tuple:
    """"1997-2026" -> (1997, 2026); a tuple passes through."""
    if isinstance(text, tuple):
        return text
    try:
        first, last = (int(part) for part in str(text).split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: write the fold seasons as 1997-2026") from None
    return first, last


def swap_options(swap, args: argparse.Namespace):
    """The step-5 settings with --applied-share applied."""
    if not 0.0 <= args.applied_share <= 1.0:
        raise SystemExit("--applied-share is between 0 (step 5 moves no one) and 1")
    return replace(swap, applied_share=float(args.applied_share))


def shrink_options(shrink, args: argparse.Namespace):
    """settings.shrink with the command line's fold folders, fold seasons and nearest count."""
    return replace(shrink, folds_tag=args.folds, fold_seasons=args.fold_seasons, nearest=args.nearest,
                   free_games_part=args.free_games_part, defence_factors=args.defence_factor,
                   extrapolate_folds_tag=args.extrapolate_folds, within_team_layer=args.within_team_layer,
                   within_factors=args.within_factors, within_nearest=args.within_nearest)


def _add_applied_share(parser) -> None:
    parser.add_argument("--applied-share", type=float, default=PRODUCT.swap.applied_share, metavar="K",
                        help="the share of step 5's type prediction applied: 0 leaves step 4's ratings exactly as "
                             "they are (experiment 82: the swaps' lesson moved into the second prior) "
                             "(default %(default)s)")


def _add_types(parser) -> None:
    parser.add_argument("--types", action="store_true",
                        help="also write outputs/<NAME>_types.csv: the swap type model fitted on every season")


def _add_build(commands) -> None:
    build = commands.add_parser(
        "build", help="all five steps in one run: the ratings tables after steps 3, 4 and 5",
        description="Steps 1-5 for every season asked for, in one run: rate (steps 1-3), the prior shrink (step "
                    "4) and the swap adjustment (step 5).  Writes outputs/season_ratings_<NAME>_step3.parquet, "
                    "_step4.parquet and outputs/season_ratings_<NAME>.parquet once, at the end, with step 4's "
                    "multipliers in outputs/csv/season_ratings_<NAME>_step4_multipliers.csv.  The product "
                    "setting's default name is product, so a plain `openrapm build` writes the published "
                    "table, outputs/season_ratings_product.parquet.  Step 5 trains on the other seasons of the "
                    "same table: a table of one season gets no swap adjustment.")
    _add_setting_options(build)
    _add_folds_tag(build)
    _add_types(build)
    _add_applied_share(build)
    build.add_argument("--replace-seasons", action="store_true",
                       help="write the seasons asked for into the tables already under --name, in place of their "
                            "rows there, every other season's rows kept as they are: `openrapm build --seasons 2027 "
                            "--replace-seasons` puts the season in progress into the published table each morning")
    build.set_defaults(run=_run_build)


def _add_wins(commands) -> None:
    wins = commands.add_parser(
        "wins", help="wins over starter average: its columns written into a ratings table",
        description="How many regular-season wins each player added to his team over an average starter.  Writes "
                    "the columns wosa_off, wosa_def, wosa_pace, wosa, pace_effect, leverage, starts_rs, minutes_rs, "
                    "above_off, above_def, leverage_off and leverage_def "
                    "into outputs/season_ratings_<NAME>.parquet, and each season's bar and win model to "
                    "outputs/csv/wins_<NAME>_seasons.csv.  `openrapm build` adds them itself; this is for a table "
                    "built before them.  No rating moves.")
    wins.add_argument("--name", default="product", metavar="NAME",
                      help="the table is outputs/season_ratings_<NAME>.parquet (default %(default)s)")
    wins.add_argument("--seasons", type=parse_seasons, default=None,
                      help="compute only these seasons, the others keep theirs: 2026, 2017-2026 or 2017,2018 (default "
                           "every season of the table; the table must already carry the columns)")
    wins.add_argument("--rebuild-regular", action="store_true",
                      help="first rate each finished season from its regular season alone, about 4 minutes a season "
                           "a process, in outputs/season_ratings_<NAME>_regular.parquet; the wins read those ratings, "
                           "and a stopped run goes on from the seasons it finished")
    _add_jobs(wins)
    wins.set_defaults(run=_run_wins)


def _add_jobs(parser) -> None:
    parser.add_argument("--jobs", type=int, default=default_jobs(), metavar="N",
                        help="rate the seasons in N processes at once, the same numbers sooner; cut to what free "
                             "memory holds, about 5.5 GB each (default OPENRAPM_JOBS, else %(default)s)")


def _add_rate(commands) -> None:
    rate = commands.add_parser(
        "rate", help="steps 1-3: the ratings table before the prior shrink",
        description="Steps 1-3 for every season asked for, in one run: the leave-season-out RAPM label, the "
                    "box-score prior, and the ridge that pulls each season's RAPM toward the prior.  Writes "
                    "outputs/season_ratings_<NAME>_step3.parquet once, at the end.")
    _add_setting_options(rate)
    _add_jobs(rate)
    rate.set_defaults(run=_run_rate)


def _add_shrink(commands) -> None:
    shrink = commands.add_parser(
        "shrink", help="step 4: the prior part of every rating multiplied down",
        description="Step 4 on a step-3 table: each season's prior part and games' part, split into each team's "
                    "mean and each player's deviation from it, times multipliers fitted on the within-season folds' "
                    "held-back games, offense and defense, the ratings re-centered.  Writes "
                    "outputs/season_ratings_<NAME>_step4.parquet, and the multipliers of every season to "
                    "outputs/csv/season_ratings_<NAME>_step4_multipliers.csv.")
    shrink.add_argument("--base", required=True, metavar="NAME",
                        help="outputs/<NAME>.parquet, a step-3 table (season_ratings_<name>_step3)")
    shrink.add_argument("--setting", choices=("product", "test"), default="product",
                        help="product: a season's multipliers come from every fold season but itself.  test: also "
                             "not from the seasons either side of it (default %(default)s)")
    _add_folds_tag(shrink)
    shrink.add_argument("--name", help="the table is outputs/season_ratings_<NAME>_step4.parquet (default the "
                                       "base's name: season_ratings_X_step3 gives X)")
    shrink.set_defaults(run=_run_shrink)


def _add_swap(commands) -> None:
    swap_parser = commands.add_parser(
        "swap", help="step 5: each team's credit re-split by its lineup swaps",
        description="Step 5 on a step-4 table, off as shipped (--applied-share 0): a share of what a type model of "
                    "other seasons' lineup swaps predicts each player is under- or over-credited, given back inside "
                    "his team so no team total moves, and the spread inside teams held.  The type model trains on "
                    "the within-season folds' held-back "
                    "games, scored at step 4's multipliers, so it takes step 4's fold options.  Writes "
                    "outputs/season_ratings_<NAME>.parquet.")
    swap_parser.add_argument("--base", required=True, metavar="NAME",
                             help="outputs/<NAME>.parquet, a step-4 table (season_ratings_<name>_step4)")
    swap_parser.add_argument("--setting", choices=("product", "test"), default="product",
                             help="product: the type model trains on every other season.  test: only on seasons "
                                  "more than one away (default %(default)s)")
    swap_parser.add_argument("--name", help="the table is outputs/season_ratings_<NAME>.parquet (default the "
                                            "base's name: season_ratings_X_step4 gives X)")
    _add_folds_tag(swap_parser)
    _add_types(swap_parser)
    _add_applied_share(swap_parser)
    swap_parser.set_defaults(run=_run_swap)


def _add_folds(commands) -> None:
    folds = commands.add_parser(
        "folds", help="the within-season folds: each season rated from three quarters of its games",
        description="Each season's games are assigned to four folds at random, three times over; the season is "
                    "rated from three folds with the saved boosters and scored on the fourth.  Writes "
                    "outputs/within/<TAG>/.")
    folds.add_argument("--models", required=True, metavar="NAME",
                       help="outputs/prior_models_<NAME>.pkl, from `openrapm rate --setting test --save-models`")
    folds.add_argument("--base", required=True, metavar="NAME",
                       help="outputs/<NAME>.parquet, the table the same run wrote")
    folds.add_argument("--seasons", type=parse_seasons, default=parse_seasons("2017-2026"),
                       help="the seasons to fold: 2026, 2017-2026 or 2017,2018 (default 2017-2026)")
    folds.add_argument("--tag", default="within", help="the folder under outputs/within/ (default %(default)s)")
    folds.add_argument("--reproduce-only", action="store_true",
                       help="only rebuild each season from all of its games and check it equals the base table")
    folds.add_argument("--pieces", action="store_true",
                       help="also split each fold's games' part into pieces (on court, sat, missed, team SOS; twos, "
                            "threes, free throws), for check 145; writes pieces_<season>_r<r>_f<k>.parquet")
    folds.add_argument("--whole-season-inputs", action="store_true",
                       help="the leak control: the boosters read every input from the whole season, held-back games "
                            "included, while the ridge reads the fit games only; sizes the leak of an input that "
                            "exists only as a season total.  Never for step 4")
    folds.add_argument("--whole-season-context", action="store_true",
                       help="the second prior's leak arm: its context numbers read the whole season, held-back games "
                            "included, while the player's own box-score prior and the ridge read the fit games only.  "
                            "Needs boosters saved with --second-prior.  Never for step 4")
    folds.add_argument("--folds-per-repeat", type=int, default=4, metavar="K",
                       help="split each repeat's games into K folds, 1/K of them held back each time; step 4's folds "
                            "are built with 4 (default %(default)s)")
    folds.add_argument("--repeats", type=int, default=3, metavar="R",
                       help="how many times the games are assigned over again (default %(default)s)")
    design = folds.add_mutually_exclusive_group()
    design.add_argument("--cut", type=parse_share, default=None, metavar="SHARE",
                        help="the season so far: one fold a season, rated from its games through the day SHARE of its "
                             "regular season had been played (0.25 a quarter) and scored on the rest of the season, "
                             "playoffs included, in place of the random folds.  Never for step 4")
    design.add_argument("--so-far", type=parse_share, default=None, metavar="SHARE",
                        help="the season so far drawn at random: the games through the day SHARE of its regular season "
                             "had been played, put in folds as a whole season's are, every later game left out; the "
                             "shrink by share's folds")
    folds.add_argument("--hold-prior-scale", metavar="TABLE", default=None,
                       help="every fold's ridge holds its season's prior scales at the mean of the 8 seasons of "
                            "outputs/<TABLE>.parquet nearest it, never the season itself, rather than fitting them on "
                            "the fit games (experiment 109, a season's first days); the whole season is fitted as "
                            "shipped")
    folds.add_argument("--blend-through", type=parse_share, default=None, metavar="SHARE",
                       help="with --hold-prior-scale and --cut: the prior scales a straight line from held at a "
                            "season's first game to its own fitted ones at SHARE of its regular season, each fold's "
                            "weight its season so far's share over SHARE (prior_rapm.blend_weight)")
    folds.add_argument("--blend-from", type=parse_share, default=PRODUCT.ridge.held_scale_blend_from, metavar="SHARE",
                       help="with --blend-through: held in full until SHARE of the season, the line from there "
                            "(default %(default)s, as shipped; 0 is the line from the first game)")
    folds.add_argument("--early-columns", metavar="TAG", default=None,
                       help="Box Adj's early columns for a rating of a season short of three quarters of its games (a "
                            "--cut fold, the season in progress), their weights fitted on "
                            "outputs/early_columns/<TAG>/; an empty TAG turns them off.  Default: as the saved "
                            "boosters' build had them")
    folds.add_argument("--early-columns-set", choices=EARLY_COLUMN_SETS, default=None,
                       help="which early columns, a key of early_columns.SETS (default: the saved boosters' build's)")
    folds.add_argument("--in-progress", action="store_true",
                       help="the seasons are in progress and --models their own boosters, saved by the build that "
                            "rated them (`openrapm build --save-models`): the season so far and every fold are rated "
                            "as that build rates the season.  For the ratings' standard errors (`openrapm errors`); "
                            "never for step 4")
    _add_jobs(folds)
    folds.set_defaults(run=_run_folds)


def _run_errors(args: argparse.Namespace, cfg: dict) -> int:
    from .errors import run_errors
    return run_errors(cfg, args.name, args.seasons, [tag for tag in args.folds.split(",") if tag])


def _add_errors(commands) -> None:
    errors = commands.add_parser(
        "errors", help="every rating's standard error, from the folds that hold back a tenth of a season's games",
        description="How far each rating would land from the one shown had the season's games come out as another "
                    "draw of the same schedule: the jackknife over the folds of `openrapm folds --folds-per-repeat "
                    "10`, each fold's ratings shrunk with the season's published multipliers.  Writes "
                    "outputs/rating_errors_<NAME>.parquet, the seasons asked for in place of their rows there.")
    first, last = PRODUCT.shrink.fold_seasons
    errors.add_argument("--name", default="product",
                        help="the build whose multipliers are read and whose errors are written (default %(default)s)")
    errors.add_argument("--seasons", type=parse_seasons, default=parse_seasons(f"{first}-{last}"),
                        help="the seasons: 2026, 2017-2026 or 2017,2018 (default %(default)s)")
    errors.add_argument("--folds", metavar="TAG", default=PRODUCT.shrink.extrapolate_folds_tag,
                        help="the folds, outputs/within/<TAG>/; several with commas, each season read from the first "
                             "that holds it (default %(default)s)")
    errors.set_defaults(run=_run_errors)


def _add_stat_credits(commands) -> None:
    credits = commands.add_parser(
        "stat-credits", help="how many points per 100 each stat adds to every published rating",
        description="Every published rating's box-score prior and Box Adj split over the stats they read, by "
                    "Shapley's rule against the season's other players, each counted by his possessions "
                    "(stat_credit.py): the stats, the games' part and one constant a season add up to the rating, and "
                    "nothing is written unless they do for every player.  Writes outputs/stat_credits_<NAME>.parquet, "
                    "the seasons asked for in place of their rows there.")
    credits.add_argument("--models", required=True, metavar="NAME",
                         help="outputs/prior_models_<NAME>.pkl, the boosters and Box Adj's line the published seasons "
                              "were rated with, saved by `openrapm build --save-models` or `openrapm rate "
                              "--save-models`")
    credits.add_argument("--name", default="product",
                         help="the build whose ratings are split (default %(default)s)")
    credits.add_argument("--seasons", type=parse_seasons, default=None,
                         help="the seasons: 2026, 2017-2026 or 2017,2018 (default every season of --models)")
    credits.set_defaults(run=_run_stat_credits)


def _add_second_prior(commands) -> None:
    second = commands.add_parser(
        "second-prior", help="the swaps the second prior's line is fitted on, from the folds' held-back games",
        description="For every within-season fold: each player's box-score prior and eight context numbers (his "
                    "teammates' and opponents' box-score priors, on offense and defense, with him on the court and "
                    "on the bench) from the fit games, and the swaps of the held-back games scored at step 4.  Writes "
                    "each season's normal equations to outputs/second_prior/<TAG>/, which `rate --second-prior "
                    "TAG` fits the line on.")
    second.add_argument("--models", required=True, metavar="NAME",
                        help="outputs/prior_models_<NAME>.pkl, the boosters the folds were rated with")
    second.add_argument("--folds", required=True, metavar="TAG",
                        help="the within-season folds, comma-separated folders under outputs/within/, e.g. "
                             "poly152_early,poly152_within")
    second.add_argument("--tag", required=True, help="the folder under outputs/second_prior/")
    second.add_argument("--seasons", type=parse_seasons, default=None,
                        help="the seasons to write: 2026, 2017-2026 or 2017,2018 (default every season of the folds)")
    second.add_argument("--inputs", choices=SECOND_PRIOR_INPUTS, default=PRODUCT.prior.second_prior_inputs,
                        help="the inputs, a key of second_prior.INPUT_SETS: "
                             "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_products_centred, "
                             "shipped, is the list below and every product of two of its inputs; "
                             "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred, "
                             "shipped until 2026-12-25, is the box-score prior on both ends, the eight context "
                             "numbers, his box rates "
                             "and role, his height and weight estimated from his play-by-play counts (a panel built "
                             "with panel_body_estimate), his team's shots by zone with him on and off the court, on "
                             "defense his offensive rebound share and close-game share, and on defense from the "
                             "matchup box scores, 2018 on, how much more his own man creates than the average "
                             "attacker he faced and the turnovers his attackers committed against him over what "
                             "their rates expect; "
                             "context_types_no_age_no_body_estimate_placebo_team_zones_defence_only_matchups_centred "
                             "is that with the two estimates shuffled among the season's players; "
                             "context_types_no_age_no_body_team_zones_defence_only_matchups_centred is it without "
                             "the estimates; context_types_no_age_team_zones_defence_only_matchups_centred is that "
                             "with his listed height and weight in their place, shipped until 2026-12-11; "
                             "context_types_no_age_team_zones_defence_only_centred is that without the two "
                             "matchup inputs; context_types_no_age_team_zones_centred is that without the rebound "
                             "share and the close-game share; "
                             "context_types_team_zones_centred is that with his age; "
                             "context_types_team_rates_zones_centred adds the team's twos and threes to that "
                             "(default %(default)s)")
    second.add_argument("--target", choices=SECOND_PRIOR_TARGETS, default="whole_rating",
                        help="what the line is fitted on: whole_rating, a swap's residual with the fold's whole "
                             "ratings added back; prior_part, with only their prior parts, so its games' part stays "
                             "out of what the line may claim; rating, the within-season test itself, through the ridge "
                             "(rating_line.py) (default %(default)s)")
    second.set_defaults(run=_run_second_prior)


def _add_early_columns(commands) -> None:
    early = commands.add_parser(
        "early-columns", help="the sums Box Adj's early columns are fitted on, from folds of each season so far",
        description="For every season-so-far fold (`openrapm folds --cut`): each player's line inputs and his "
                    "missed-games gap from the fit games, and the fold's share of the within-season test's normal "
                    "equations over them, as `openrapm second-prior --target rating` writes the line's own.  Writes "
                    "outputs/early_columns/<TAG>/, which `rate --early-columns TAG` and `build --early-columns TAG` "
                    "fit the early weights on.")
    early.add_argument("--folds", required=True, metavar="TAG",
                       help="the season-so-far fold sets, comma-separated folders under outputs/within/, each built "
                            "by `openrapm folds --cut` from the boosters the line was fitted on, e.g. "
                            "looks_cut10_held,looks_cut25_held,looks_cut50_held")
    early.add_argument("--tag", required=True, help="the folder under outputs/early_columns/")
    early.add_argument("--line", metavar="TAG", default=PRODUCT.prior.second_prior,
                       help="the line the early columns stand beside, outputs/second_prior/<TAG>/ (default "
                            "%(default)s)")
    early.add_argument("--inputs", choices=SECOND_PRIOR_INPUTS, default=PRODUCT.prior.second_prior_inputs,
                       help="the line's inputs, a key of second_prior.INPUT_SETS (default %(default)s)")
    early.add_argument("--seasons", type=parse_seasons, default=None,
                       help="the seasons to write: 2026, 2017-2026 or 2017,2018 (default every season of the line's "
                            "folds)")
    early.set_defaults(run=_run_early_columns)


def parse_date(text: str) -> str:
    """A date typed as 2026-10-09, returned in that form; anything else is refused."""
    try:
        return datetime.strptime(text, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: write the date as 2026-10-09") from None


def _add_site(commands) -> None:
    site = commands.add_parser(
        "site", help="the site's data: docs/data/ratings.json, and the Detail view's, similarity, power, bias and "
                     "player-season pages' files when asked",
        description="Writes docs/data/ratings.json from the ratings table: one row per player-season with "
                    "possessions, ratings at two decimals.  --bias also writes docs/data/bias.json (for the season "
                    "the pages open on, how much higher or lower OpenRAPM rates players one standard deviation "
                    "higher in each box score stat, on-court and off-court plus-minus than a consensus of three "
                    "outside systems does, their tables from `openrapm data public-ratings`, and than the games the "
                    "ratings never saw do over the last 10 finished seasons, params/bias_held_back.json); "
                    "--openrapm-decomposition also "
                    "writes docs/data/decompose_openrapm.json and ratings_list.json (every published rating split "
                    "into box score, Box Adj, on court, off court and team SOS, which solves step 3 again for every "
                    "season; run it after every `openrapm build`); --similarity also writes "
                    "docs/data/similarity/ (each player-season's nearest player-seasons of other players, by the "
                    "distance between their standardized inputs); --power also writes docs/data/power.json; "
                    "--player-seasons also writes docs/data/player_seasons/.  The pages' wording is not changed.")
    site.add_argument("--ratings", metavar="FILE",
                      help="the ratings table (default outputs/season_ratings_product.parquet)")
    site.add_argument("--out-dir", metavar="DIR", help="the site folder written into (default the repository's docs/)")
    site.add_argument("--built", type=parse_date, metavar="YYYY-MM-DD",
                      help="the date every written file's meta.built shows (default: the ratings table's "
                           "modification date for ratings.json, the Detail view's files and power.json; today for "
                           "the Similarity and Bias files)")
    site.add_argument("--bias", action="store_true",
                      help="also the Bias page's file, written last, from the outside systems' stored tables")
    site.add_argument("--openrapm-decomposition", action="store_true",
                      help="also the Detail view's file and the ratings page's list (rerun after every build)")
    site.add_argument("--similarity", action="store_true",
                      help="also the similar seasons' files: each player-season's nearest seasons of other players")
    site.add_argument("--power", action="store_true",
                      help="also the power ratings page's file: the latest season's ratings times each player's "
                           "share of his team's possessions over its last 10 games")
    site.add_argument("--power-forecast", action="store_true",
                      help="with --power: the page's one rating, Power at its multipliers plus the last-10 stats "
                           "(power_forecast.py); the morning job passes it")
    site.add_argument("--player-seasons", action="store_true",
                      help="also the player-season page's files: what each stat adds to a player's rating, from "
                           "`openrapm stat-credits`' table; a season whose stats are not the ratings table's is named "
                           "and left as it was, and the command then exits 1")
    site.set_defaults(run=_run_site)


def _add_compare(commands) -> None:
    compare = commands.add_parser(
        "compare", help="two parquet tables, value by value",
        description="Prints IDENTICAL-BYTES, IDENTICAL-VALUES or DIFFERENT, then each difference: columns, rows, "
                    "row order, data types and the largest absolute difference per numeric column.  Exits 1 "
                    "when the tables differ.")
    compare.add_argument("a", help="the first parquet file")
    compare.add_argument("b", help="the second parquet file")
    compare.add_argument("--season", type=int, help="compare one season of each table")
    compare.add_argument("--ignore", default="", help="columns to leave out, comma-separated")
    compare.add_argument("--key", default="player_id,season",
                         help="the columns rows are aligned on when their order differs (default %(default)s)")
    compare.set_defaults(run=_run_compare)


def _add_glossary(commands) -> None:
    glossary = commands.add_parser(
        "glossary", help="GLOSSARY.md's table of the prior's columns, written from features.py",
        description="Rewrites the table between GLOSSARY.md's lines <!-- generated: features --> and <!-- end "
                    "generated --> from features.py's catalog; nothing else in the file changes.")
    glossary.add_argument("--check", action="store_true",
                          help="only compare: exit 1 when the table and features.py differ")
    glossary.set_defaults(run=_run_glossary)


def build_parser() -> argparse.ArgumentParser:
    """The `openrapm` parser: the global --config, then one subcommand."""
    parser = argparse.ArgumentParser(prog="openrapm", description="OpenRAPM: one rating per NBA player per season.")
    parser.add_argument("--config", help="the config.yaml to read (default $OPENRAPM_CONFIG, else the repository's)")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    add_data(commands)
    _add_build(commands)
    _add_rate(commands)
    _add_shrink(commands)
    _add_swap(commands)
    _add_wins(commands)
    _add_folds(commands)
    _add_errors(commands)
    _add_stat_credits(commands)
    _add_second_prior(commands)
    _add_early_columns(commands)
    _add_site(commands)
    _add_compare(commands)
    _add_glossary(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, read the config and run the command; returns the exit status."""
    use_utf8()
    args = build_parser().parse_args(argv)
    args.argv = ["openrapm", *(sys.argv[1:] if argv is None else argv)]
    from ..data.config import load_config
    return int(args.run(args, load_config(args.config)) or 0)
