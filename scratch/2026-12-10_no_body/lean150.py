"""Experiment 150's reading 7 (notes/DECISIONS.md, "Experiment 150"): the held-back lean on defense, on the target
the defense rating is fitted to, of the big men and the perimeter fifths against the average player, read on any
build's within-season test folds, 2018-2026, by the wing defense study's own code.  Read-only: no rating moves.

Where the study's figure comes from.  "Big men +0.47" (notes/DECISIONS.md, 2026-12-08, the table "Against the average
player": +0.466, standard error 0.060, 9 of 9 seasons above 0) is the second review's fit,
scratch/2026-12-08_wing_defense/review2/p4_null_and_error.py: model "perimeter fifths", run "width free", stage
"target_miss", the defense end, trait "bigflag", on build rd143's folds (outputs/wing_defense/review2/
p4_real_seasons.csv), each group then put against the average player by 37_sheet_head.py's `average_player`.  It is
not 36_own_target.py: that script's fifths come from 32_shape.py and its `small` and `big` levels are dropped from its
rows.  This script runs p4's real fits as p4 runs them (its `perimeter_z`, `PERIMETER_NAMES`, `STAGES`, `FOLD_ORDER`,
probe 3's `components`, the review's `rv` loaders and the study's `lean.Season.fit`), on the asked build's held-back
stints and fold files; p4's shuffled copies and its resampled error bar are not run.

Words
    held-back stints   every stint (a stretch of play with the same ten players) of the games a fold held back, both
                       fives, with the ten players' ratings from that fold's fit games (the other three quarters of the
                       season), as 05_extract.py saves them.  The ratings are check 151's `step4` stage: the fold's
                       rating after the shrink of step 4, multipliers from the 8 nearest fold seasons under the test
                       rule, the stage the within-season test scores (the swap step is not in it)
    defense target     what the defense rating is fitted to (points_with_expected_opponent_threes_late_as_scored):
                       free throws at the shooter's expected rate, and three quarters of the opponents' three-point
                       makes over the shooters' own percentages taken off.  The miss on it is the target minus the ten
                       players' rating sums.  "as scored" is the miss on points as scored; "three-point part" is the
                       part the defense target takes off
    height guarded     a defender's mean listed height of the attackers he guarded in the fold's fit games, weighted by
                       matchup possessions (the league's matchup data, 2018 on).  Listed height enters only here, to
                       sort the defenders into groups as the study did; it is no input of any rating
    big men            in each fold, the defenders in the top third of height guarded, weighted by possessions
    perimeter fifths   the other defenders with a height guarded, cut into fifths, weighted by possessions, by
                       assignment: guarded minus faced, how much more self-creation per 100 the attackers he guarded
                       have than the average attacker of the fives he faced (30_floor_or_assignment.py)
    lean               the weighted least-squares coefficient of the miss, the fold's team levels fitted out (check
                       151's), on each five's count of players in each group, the middle fifth left out, with the
                       "width free" terms beside it (lean.py: garbage time, the margin, both fives' playing time, the
                       count of stand-ins, and the two rating sums, their spreads, squares and product); one fit for a
                       season's twelve folds.  Positive: the held-back games say the group defends BETTER than rated,
                       points per 100 for one such player on the floor
    against the average player
                       each group's lean minus the possession-weighted average player's, weights 2/15 for each
                       perimeter fifth and 1/3 for the big men (the middle fifth's lean is 0), season by season
    mean, standard error, seasons above 0
                       over the seasons read: the mean, the standard deviation over seasons divided by the root of
                       their count, and how many seasons are above 0

Each group's traits come from the study's files, outputs/wing_defense/fold_traits and faced, built from rd143's folds:
which games each fold holds back, and each player's possessions and self-creation in the fit games.  Every build of
the chain holds back the same games (checked for wing149, rebuilt_base and noise_wing149 on 2026-12-10), so the same
files serve any build; the script stops if the asked build's folds disagree with rd143's on any of the three.

    .venv/Scripts/python scratch/2026-12-10_no_body/lean150.py --build wing149
    .venv/Scripts/python scratch/2026-12-10_no_body/lean150.py --build oncourt150
    .venv/Scripts/python scratch/2026-12-10_no_body/lean150.py --compare wing149,oncourt150
    .venv/Scripts/python scratch/2026-12-10_no_body/lean150.py --build rd143 --stints outputs/wing_defense/stints
        (the study's own build on the study's extract, read only: compared line by line with p4_real_seasons.csv)

A build's held-back stints are extracted first into outputs/oncourt150/lean/<build>/stints (05_extract.py; a season
on disk is skipped, so a stopped run resumes), unless --stints names a folder already extracted.  The extraction
refuses to start until all 360 folds of 1997-2026 are on disk: a chain writes <build>_within before <build>_early,
and its step 4 (season_ratings_<build>_step4.parquet) comes after both.  The fits are always run again.  Times at one
process below normal priority, 2026-12-10, with experiment 150's build running beside: the extraction 16 seconds to
fit step 4's within layer, 8 more for the first season and about 1 for each further one (24 seconds for wing149's
2019; 31 for nine seasons in 05_extract's log of 2026-12-09); the fits about 1 second a season; a whole build of nine
seasons about a minute.  Writes, in outputs/oncourt150/lean/<build>/:
    fits_<build>.csv              every fit's coefficients, the columns of p4_real_seasons.csv
    groups_by_season_<build>.csv  each season, part of the miss and group: the lean against the middle fifth and
                                  against the average player
    groups_<build>.csv            the same over the seasons: mean, standard error, seasons above 0
and with --compare A,B, outputs/oncourt150/lean/compare_A_B.csv: each group in both builds and B minus A, season by
season paired.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "scratch" / "2026-12-08_wing_defense"
sys.path.insert(0, str(STUDY / "review2"))
sys.path.insert(0, str(STUDY))
import wd  # noqa: E402
import lean  # noqa: E402
import rv  # noqa: E402
import p3_channels as p3  # noqa: E402
import p4_null_and_error as p4  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

LEAN = ROOT / "outputs" / "oncourt150" / "lean"
REFERENCE = "rd143"                       # the build whose folds the study's fold traits and faced were built from
STUDY_FITS = wd.OUT / "review2" / "p4_real_seasons.csv"
RUN = "width free"
MODELS = {"assignment alone": rv.both("a"),                                   # p4's three models, as p4 names them
          "perimeter top or bottom": rv.both("ap_pos", "ap_neg", "bigflag"),
          "perimeter fifths": rv.both("pq1", "pq2", "pq4", "pq5", "bigflag")}
WEIGHTS = {"pq1": 2 / 15, "pq2": 2 / 15, "pq4": 2 / 15, "pq5": 2 / 15, "bigflag": 1 / 3}   # 37_sheet_head.py's
GROUPS = {"pq1": "perimeter, bottom fifth by assignment", "pq2": "perimeter, second fifth",
          "middle": "perimeter, middle fifth", "pq4": "perimeter, fourth fifth", "pq5": "perimeter, top fifth",
          "bigflag": "big men"}
PARTS = {"miss": "as scored", "target_miss": "defense target", "three_part": "three-point part"}
COMPARED = ("poss_off", "self_creation_per100", "height_in")   # the fold-file columns the study's traits were built on
FOLD_SEASONS = range(1997, 2027)          # the fold seasons step 4's multipliers are fitted on

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_seasons(text: str) -> list:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


# ------------------------------------------------------------------------------------------------- one build's folds
def fold_folders(build: str) -> list:
    return [lean.WITHIN / f"{build}_early", lean.WITHIN / f"{build}_within"]


def fold_file_of(build: str):
    """lean.fold_file for any build's folds, as lean147.py's `use_arm` makes it."""
    def fold_file(season: int, repeat: int, fold: int) -> Path:
        name = f"players_{season}_r{repeat}_f{fold}.parquet"
        for folder in fold_folders(build):
            if (folder / name).exists():
                return folder / name
        raise FileNotFoundError(f"{build}: {name}")
    return fold_file


def folds_table(build: str, season: int) -> pd.DataFrame:
    """Which fold of each repeat holds each game of the season back."""
    for folder in fold_folders(build):
        if (folder / f"folds_{season}.parquet").exists():
            return pd.read_parquet(folder / f"folds_{season}.parquet")
    raise SystemExit(f"{build} has no folds for {season} in {[str(f) for f in fold_folders(build)]}")


def column_gap(a: np.ndarray, b: np.ndarray) -> float:
    """The largest difference of two columns; infinite when one has a value where the other has none."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    ok = ~np.isnan(a)
    return float(np.abs(a[ok] - b[ok]).max()) if ok.any() else 0.0


def check_same_games(build: str, seasons: list) -> None:
    """Stop unless the build's folds hold back rd143's games and give every player rd143's fit-game possessions,
    self-creation and height (where both files have the column): the study's traits were built from those."""
    if build == REFERENCE:
        return
    import pyarrow.parquet as pq
    mine, theirs = fold_file_of(build), fold_file_of(REFERENCE)
    for season in seasons:
        if not folds_table(build, season).equals(folds_table(REFERENCE, season)):
            raise SystemExit(f"{build} {season}: the folds hold back other games than {REFERENCE}'s")
        for repeat, fold in p4.FOLD_ORDER:
            a_path, b_path = mine(season, repeat, fold), theirs(season, repeat, fold)
            columns = [c for c in COMPARED if c in set(pq.read_schema(a_path).names) & set(pq.read_schema(b_path).names)]
            a = pd.read_parquet(a_path, columns=["player_id", "side", *columns]).sort_values(["player_id", "side"])
            b = pd.read_parquet(b_path, columns=["player_id", "side", *columns]).sort_values(["player_id", "side"])
            if len(a) != len(b) or not (a[["player_id", "side"]].to_numpy() == b[["player_id", "side"]].to_numpy()).all():
                raise SystemExit(f"{build} {season} r{repeat} f{fold}: other players than {REFERENCE}'s fold")
            gap = max((column_gap(a[c], b[c]) for c in columns), default=0.0)
            if "poss_off" not in columns or gap > 1e-9:
                raise SystemExit(f"{build} {season} r{repeat} f{fold}: the fit-game columns {columns} differ from "
                                 f"{REFERENCE}'s by {gap:.2e}")
    print(f"{build}'s folds hold back {REFERENCE}'s games with its players, possessions and self-creation, "
          f"{seasons[0]}-{seasons[-1]}", flush=True)


def use_build(build: str, stints: Path) -> None:
    """Point the study's modules at one build: its held-back stints and its fold files.  The fold files are read for
    their players and possessions alone (rv.FILE_COLUMNS emptied): the groups and the assignment are read from the
    study's fold traits and faced, and a build without height and weight columns reads the same way."""
    lean.STINTS = stints
    lean.fold_file = fold_file_of(build)
    rv.FILE_COLUMNS = ()


def check_folds_complete(build: str) -> None:
    """Stop unless every fold of 1997-2026 is on disk: the extraction fits step 4's multipliers for a season on the
    build's folds of the seasons around it, takes whatever folds are on disk without a word, and a chain writes
    <build>_within (2017-2026) before <build>_early (1997-2016).  Its step 4, season_ratings_<build>_step4, comes
    after both."""
    missing = []
    for season in FOLD_SEASONS:
        for repeat, fold in p4.FOLD_ORDER:
            stem = f"{season}_r{repeat}_f{fold}"
            names = (f"players_{stem}.parquet", f"test_{stem}.npz", f"fold_{stem}.json")
            if not any(all((folder / name).exists() for name in names) for folder in fold_folders(build)):
                missing.append(stem)
    if missing:
        raise SystemExit(f"{build}: {len(missing)} of {len(FOLD_SEASONS) * len(p4.FOLD_ORDER)} folds are not on disk, "
                         f"among them {missing[:3]}; extract once the build's folds are all written")


def extract(build: str, seasons: list, stints: Path) -> None:
    """05_extract.py for the build's folds, the seasons not on disk; it skips a season on disk between them."""
    todo = [s for s in seasons if not (stints / f"stints_{s}.parquet").exists()]
    if not todo:
        print(f"the held-back stints of {seasons[0]}-{seasons[-1]} are on disk: {stints}", flush=True)
        return
    check_folds_complete(build)
    m05 = _load("wing_defense_extract", STUDY / "05_extract.py")
    started = time.time()
    m05.main(["--folds", build, "--out", str(stints), f"--first={todo[0]}", f"--last={todo[-1]}"])
    print(f"extraction: {time.time() - started:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------------- the fits
def season_fits(season: int, cache) -> list:
    """p4_null_and_error.py's real fits of one season, its lines for them unchanged: the three parts of the miss with
    the team levels out, the groups' five sums, the three models, both runs; rows with the study's sign."""
    tables = rv.raw_tables(season)
    by_fold = dict(zip(p4.FOLD_ORDER, tables))
    designs = {"pts": cache.season(season, "pts"), "ft": cache.season(season, p3.FT),
               "def": cache.season(season, p3.DEF)}
    at = designs["pts"].rows.reset_index()
    place = pd.Series(at["index"].to_numpy(), index=pd.MultiIndex.from_arrays(
        [at["stint"].to_numpy(np.int64), at.is_home_off.to_numpy().astype(np.int64)]))
    data = rv.load_season(season)
    assert [(f.repeat, f.fold) for f in data.folds] == list(p4.FOLD_ORDER), "a fold's held-back stints are missing"
    assert all((by_fold[(f.repeat, f.fold)][0] == f.ids).all() for f in data.folds)
    pieces = {name: [] for name in p4.STAGES}
    league = {"p2": 0.5, "p3": 0.36, "pf": 0.78}       # p4's: the channels are not read here
    for fold in data.folds:
        g = fold.stints
        key = pd.MultiIndex.from_arrays([g.stint.to_numpy(np.int64), g.is_home_off.to_numpy().astype(np.int64)])
        index = place.reindex(key).to_numpy()
        assert np.isfinite(index).all(), "a held-back stint has no row in the season's design"
        comp = p3.components(g, index.astype(np.int64), designs, league)
        block = fold.project(np.column_stack([comp[name] for name in p4.STAGES]))
        for j, name in enumerate(p4.STAGES):
            pieces[name].append(block[:, j])
    for name in p4.STAGES:
        data.y[name] = np.concatenate(pieces[name])
        data.free[name] = data.free["shipped"]
    columns = rv.columns_from(lambda k, fold: p4.perimeter_z(by_fold[(fold.repeat, fold.fold)][2], fold.poss),
                              p4.PERIMETER_NAMES)
    return rv.signed(data.fit(columns, MODELS, stages=p4.STAGES), season=season)


def against_average(fits: pd.DataFrame) -> pd.DataFrame:
    """37_sheet_head.py's `average_player`, kept season by season: each group's lean in the perimeter fifths' fit
    (width free, the defense end) against the middle fifth, and against the possession-weighted average player."""
    part = fits[(fits.model == "perimeter fifths") & (fits.run == RUN) & (fits.end == "defense")]
    rows = []
    for stage in p4.STAGES:
        wide = part[part.stage == stage].pivot(index="season", columns="trait", values="value")
        average = sum(wide[name] * weight for name, weight in WEIGHTS.items())
        for name in GROUPS:
            against_middle = pd.Series(0.0, index=wide.index) if name == "middle" else wide[name]
            for season in wide.index:
                rows.append(dict(season=int(season), stage=stage, part=PARTS[stage], group=name, label=GROUPS[name],
                                 against_middle_fifth=float(against_middle[season]),
                                 against_average_player=float(against_middle[season] - average[season])))
    return pd.DataFrame(rows)


def over_seasons(values: pd.Series) -> dict:
    v = values.to_numpy(float)
    return {"mean": float(v.mean()), "standard_error": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan,
            "seasons_above_0": int((v > 0).sum()), "seasons": len(v)}


def summarize(by_season: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (stage, group), part in by_season.groupby(["stage", "group"], sort=False):
        rows.append(dict(stage=stage, part=PARTS[stage], group=group, label=GROUPS[group],
                         against_middle_fifth=float(part.against_middle_fifth.mean()),
                         **over_seasons(part.sort_values("season").against_average_player)))
    return pd.DataFrame(rows)


def report(build: str, summary: pd.DataFrame, by_season: pd.DataFrame) -> None:
    seasons = sorted(by_season.season.unique())
    span = f"{seasons[0]}-{seasons[-1]}" if len(seasons) > 1 else str(seasons[0])
    big = summary[(summary.stage == "target_miss") & (summary.group == "bigflag")].iloc[0]
    print(f"\n{build}, {span}: the big men on the defense target, against the average player: {big['mean']:+.3f}, "
          f"standard error {big.standard_error:.3f}, above 0 in {big.seasons_above_0} of {big.seasons} seasons "
          "(positive: the held-back games say they defend better than rated)")
    print("\nevery group against the average player, width free, the defense end, points per 100 for one such player:")
    wide = summary.set_index(["label", "part"])[["mean", "standard_error", "seasons_above_0"]].unstack("part")
    wide = wide.reorder_levels([1, 0], axis=1)[[(PARTS[s], k) for s in p4.STAGES
                                                for k in ("mean", "standard_error", "seasons_above_0")]]
    print(wide.reindex(list(GROUPS.values())).round(3).to_string())
    print("\nthe big men on the defense target, season by season:")
    line = by_season[(by_season.stage == "target_miss") & (by_season.group == "bigflag")].set_index("season")
    print(line[["against_average_player", "against_middle_fifth"]].round(3).T.to_string())


def check_against_study(fits: pd.DataFrame) -> None:
    """On rd143: every fit against the study's own file, and the big men's figure against +0.466."""
    if not STUDY_FITS.exists():
        return
    study = pd.read_csv(STUDY_FITS)
    keys = ["season", "stage", "run", "model", "trait", "end"]
    both = fits.merge(study, on=keys, suffixes=("", "_study"))
    gap = (both.value - both.value_study).abs()
    print(f"\nagainst the study's {STUDY_FITS.relative_to(ROOT)}: {len(both)} of {len(fits)} coefficients matched, "
          f"largest difference {gap.max():.2e}")
    seasons = sorted(fits.season.unique())
    mine = summarize(against_average(fits))
    theirs = summarize(against_average(study[study.season.isin(seasons)]))
    a = mine[(mine.stage == "target_miss") & (mine.group == "bigflag")].iloc[0]
    b = theirs[(theirs.stage == "target_miss") & (theirs.group == "bigflag")].iloc[0]
    print(f"the big men on the defense target: {a['mean']:+.3f} (standard error {a.standard_error:.3f}) here, "
          f"{b['mean']:+.3f} ({b.standard_error:.3f}) from the study's file, same seasons")


def compare(first: str, second: str) -> int:
    """Each group in both builds, season by season paired: the second build minus the first."""
    frames = {name: pd.read_csv(LEAN / name / f"groups_by_season_{name}.csv") for name in (first, second)}
    joined = frames[first].merge(frames[second], on=["season", "stage", "part", "group", "label"],
                                 suffixes=(f"_{first}", f"_{second}"))
    rows = []
    for (stage, group), part in joined.groupby(["stage", "group"], sort=False):
        part = part.sort_values("season")
        a, b = part[f"against_average_player_{first}"], part[f"against_average_player_{second}"]
        diff = over_seasons(b - a)
        rows.append(dict(part=PARTS[stage], group=GROUPS[group], **{first: a.mean(), second: b.mean()},
                         difference=diff["mean"], standard_error=diff["standard_error"],
                         seasons_higher=diff["seasons_above_0"], seasons=diff["seasons"]))
    table = pd.DataFrame(rows)
    table.to_csv(LEAN / f"compare_{first}_{second}.csv", index=False)
    seasons = sorted(joined.season.unique())
    print(f"against the average player, width free, the defense end, {seasons[0]}-{seasons[-1]}: {second} minus "
          f"{first}, paired season by season (seasons_higher: seasons where {second}'s lean is above {first}'s)")
    print(table.round(3).to_string(index=False))
    return 0


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--build", default="", help="the folds outputs/within/<build>_early and <build>_within")
    parser.add_argument("--seasons", type=parse_seasons, default=list(rv.SEASONS), help="e.g. 2018-2026 or 2019")
    parser.add_argument("--stints", default="", help="a folder of held-back stints already extracted from the "
                        "build's folds, read instead of extracting, e.g. outputs/wing_defense/stints for rd143")
    parser.add_argument("--out", default="", help="default outputs/oncourt150/lean/<build>")
    parser.add_argument("--compare", default="", metavar="A,B", help="read two builds' results already written")
    args = parser.parse_args(argv)
    if args.compare:
        return compare(*args.compare.split(","))
    if not args.build:
        parser.error("give --build or --compare")
    seasons = sorted(args.seasons)
    if not set(seasons) <= set(rv.SEASONS):
        parser.error(f"the matchup data, and so the groups, cover {rv.SEASONS[0]}-{rv.SEASONS[-1]} only")
    out = Path(args.out) if args.out else LEAN / args.build
    out = out if out.is_absolute() else ROOT / out
    started = time.time()
    check_same_games(args.build, seasons)
    out.mkdir(parents=True, exist_ok=True)
    if args.stints:
        stints = Path(args.stints) if Path(args.stints).is_absolute() else ROOT / args.stints
    else:
        stints = out / "stints"
        extract(args.build, seasons, stints)
    missing = [s for s in seasons if not (stints / f"stints_{s}.parquet").exists()]
    if missing:
        raise SystemExit(f"no held-back stints for {missing} in {stints}")
    use_build(args.build, stints)
    lean.checks().stop_on_stale_pieces(wd.config(), seasons)     # the designs are read, never rebuilt into the cache
    from openrapm.data.designs import DesignCache
    rows = []
    with one_thread():
        cache = DesignCache(wd.config(), keep=4)
        for season in seasons:
            at = time.time()
            rows += season_fits(season, cache)
            print(f"  {season}: fitted ({time.time() - at:.0f}s)", flush=True)
    fits = pd.DataFrame(rows)
    by_season = against_average(fits)
    summary = summarize(by_season)
    fits.to_csv(out / f"fits_{args.build}.csv", index=False)
    by_season.to_csv(out / f"groups_by_season_{args.build}.csv", index=False)
    summary.to_csv(out / f"groups_{args.build}.csv", index=False)
    report(args.build, summary, by_season)
    if args.build == REFERENCE:
        check_against_study(fits)
    print(f"\ndone in {time.time() - started:.0f}s: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
