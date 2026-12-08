"""Do the held-back games say the defenders whose attackers do less against them are rated too low?  (registered in
notes/DECISIONS.md, 2026-12-08 2:07 PM, "what his attackers do against him, registered")

The traits of 41_matchup_results.py (eight at the event and the same eight by time, the addition of 2:18 PM), each
from a fold's fit games alone, 2018-2026, read as every lean of the study (lean.py) on each part of the held-back miss (36_own_target.add_parts: as scored, the defense target, the
three-point part, the free-throw part, the offense target), both width runs.  Positive: the held-back games say the
defenders high in the trait are better than rated; points per 100 for one player one standard deviation higher.

  alone                          the trait over all players; the same unpadded
  perimeter and big              the trait standardized among the defenders who guard the small or the middle and,
                                 beside it, among those who guard the big (09's groups, their levels free)
  beside the control             the trait with matchup_team_points_taken_away_per100 beside it
  beside who he guards           with faced and assignment (30) beside it
  beside who he guards, starts and the box score
                                 with games_started_share, steals, blocks, fouls, defensive rebounds and height too
  the three primaries together   points, shots and turnovers of one set in one fit; and beside who he guards, starts
                                 and the box score
  the points split               shots, free throws, shot making and turnovers of one set in one fit
  at the event beside by time    the two versions of one trait in one fit
  fifths                         each primary's fifths of the players with a value, and of the perimeter defenders,
                                 each fifth against the middle one (the count of flagged players on the floor)
  last season's                  the defender's whole previous season in place of this season's, and beside it
                                 (rated seasons 2019-2026)

100 shuffled copies on the defense target: every player is handed another player's career in all sixteen traits at
once (lean.Careers), for the alone, perimeter and big, beside and together fits.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/42_results_lean.py [--draws=100]
    .venv/Scripts/python scratch/2026-12-08_wing_defense/42_results_lean.py --summary

Writes outputs/wing_defense/results_lean/real_<season>.parquet and null_<season>.parquet (a season on disk is
skipped), then results_lean.csv, results_lean_seasons.csv and results_verdicts.csv.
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


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m36 = _load("own_target", "36_own_target.py")
m41 = _load("matchup_results", "41_matchup_results.py")
m09, m30, m32 = m36.m09, m36.m30, m36.m32

TRAITS, RAW, PRIMARY, CONTROL = m41.TRAITS, m41.RAW, m41.PRIMARY, m41.CONTROL
LAST = tuple(t + ".last_season" for t in TRAITS)
ROLE = ("faced", "assignment")
RIVALS = (m30.STARTS, *m30.BOX)
COLUMNS = (*TRAITS, *RAW, *LAST, *ROLE, *RIVALS)
NULL_NAMES = (*TRAITS, *ROLE, *RIVALS)
ENDS = ("offense", "defense")
FIFTHS = m32.FIFTHS
FAMILIES = {"at the event": m41.EVENT, "by time": m41.BY_TIME}
SPLIT = (1, 3, 6, 2)                # shots, free throws, shot making and turnovers, by their place in a set
GROUPS = "perimeter and big"
GUARDS = "beside who he guards"
EVERYTHING = "beside who he guards, starts and the box score"
SEASONS = range(2018, 2027)
SEED = 20261208
OUT = wd.OUT / "results_lean"
KEYS = ["stage", "run", "model", "trait", "what", "end"]


def raw_tables(season: int) -> list:
    """[(ids, poss, players x COLUMNS raw)] for each fold of the season, in lean's fold order."""
    faced = m30.build_faced(season)
    matchup = lean.matchup_traits(season)
    results = pd.read_parquet(m41.FOLDS / f"{season}.parquet")
    last_file = m41.WHOLE / f"{season - 1}.parquet"
    last = pd.read_parquet(last_file).set_index("player_id")[list(TRAITS)] if last_file.exists() else None
    parts = []
    for repeat in range(3):
        for fold in range(4):
            try:
                ids, poss, table = lean.fold_players(season, repeat, fold, RIVALS, matchup)
            except FileNotFoundError:
                continue
            mine = results[(results.repeat == repeat) & (results.fold == fold)].set_index("player_id")
            of_fold = faced[(faced.repeat == repeat) & (faced.fold == fold)].set_index("player_id").faced
            out = table[list(RIVALS)].copy()
            out["faced"] = of_fold.reindex(table.index).to_numpy(float)
            out["assignment"] = table[m30.GUARDED].to_numpy(float) - out.faced.to_numpy(float)
            out = out.join(mine[[*TRAITS, *RAW]])
            for trait in TRAITS:
                out[trait + ".last_season"] = (last[trait].reindex(out.index).to_numpy(float) if last is not None
                                               else np.nan)
            parts.append((ids, poss, out[list(COLUMNS)]))
    return parts


def both(*names) -> list:
    return [f"{n}|{end}" for n in names for end in ENDS]


def columns_from(values_of_fold, names: tuple, fixed: list | None = None):
    """Every column of `names` as a five's summed standardized value on each end; with `fixed`, the first
    len(TRAITS) columns also standardized among the perimeter defenders and among the big men, and the groups'
    levels."""
    def columns(k, fold):
        raw = values_of_fold(k, fold)
        z = lean.standardize(raw, fold.poss)
        out = {}
        for end, p in lean.ENDS:
            sums = lean.lineup_sum(z, fold.where[p])
            for j, name in enumerate(names):
                out[f"{name}|{end}"] = sums[:, j]
        if fixed is not None:
            keep, n = fixed[k], len(TRAITS)
            z_perimeter = lean.standardize(raw[:, :n], fold.poss, keep["perimeter"])
            z_big = lean.standardize(raw[:, :n], fold.poss, keep["bigs"])
            flags = np.column_stack([keep["small"], keep["big"]])
            for end, p in lean.ENDS:
                where = fold.where[p]
                perimeter, bigs, groups = (lean.lineup_sum(v, where) for v in (z_perimeter, z_big, flags))
                out[f"small|{end}"], out[f"big|{end}"] = groups[:, 0], groups[:, 1]
                for j, name in enumerate(TRAITS):
                    out[f"{name}.perimeter|{end}"] = perimeter[:, j]
                    out[f"{name}.big|{end}"] = bigs[:, j]
        return out
    return columns


def fifth_columns(values_of_fold, fixed: list):
    """For each primary, a flag for each fifth but the middle one, by fifths of the possessions of the players with
    a value and of the perimeter defenders: the count of flagged players in each five."""
    def columns(k, fold):
        raw = values_of_fold(k, fold)
        everyone = np.ones(len(fold.ids), dtype=bool)
        flags, names = [], []
        for j, trait in enumerate(TRAITS):
            if trait not in PRIMARY:
                continue
            for group, member in (("everyone", everyone), ("perimeter", fixed[k]["perimeter"])):
                fifth = m32.fifth_of(raw[:, j], fold.poss, member)
                for q, label in zip((0, 1, 3, 4), FIFTHS):
                    flags.append((fifth == q).astype(float))
                    names.append(f"{trait}.{group}.{label}")
        stacked = np.column_stack(flags)
        out = {}
        for end, p in lean.ENDS:
            sums = lean.lineup_sum(stacked, fold.where[p])
            for j, name in enumerate(names):
                out[f"{name}|{end}"] = sums[:, j]
        return out
    return columns


def models(with_last: bool) -> dict:
    out = {}
    for t in TRAITS:
        out[f"alone::{t}"] = both(t)
        out[f"alone, unpadded::{t}"] = both(t + "_raw")
        out[f"{GROUPS}::{t}"] = [f"{t}.{g}|{end}" for g in ("perimeter", "big") for end in ENDS] \
            + both("small", "big")
        if t != CONTROL:
            out[f"beside the control::{t}"] = both(t, CONTROL)
        out[f"{GUARDS}::{t}"] = both(t, *ROLE)
        out[f"{EVERYTHING}::{t}"] = both(t, *ROLE, *RIVALS)
        if with_last:
            out[f"last season's::{t}"] = both(t + ".last_season")
            out[f"this season's beside last season's::{t}"] = both(t, t + ".last_season")
    for family, names in FAMILIES.items():
        out[f"the three primaries together::{family}"] = both(*names[:3])
        out[f"the three primaries {EVERYTHING}::{family}"] = both(*names[:3], *ROLE, *RIVALS)
        out[f"the points split::{family}"] = both(*[names[j] for j in SPLIT])
    for event, timed in zip(m41.EVENT, m41.BY_TIME):
        out[f"at the event beside by time::{event}"] = both(event, timed)
    for t in PRIMARY:
        out[f"fifths of everyone::{t}"] = both(*[f"{t}.everyone.{label}" for label in FIFTHS])
        out[f"fifths of the perimeter defenders::{t}"] = both("small", "big",
                                                             *[f"{t}.perimeter.{label}" for label in FIFTHS])
    return out


def null_models() -> dict:
    out = {}
    for t in TRAITS:
        out[f"alone::{t}"] = both(t)
        out[f"{GROUPS}::{t}"] = [f"{t}.{g}|{end}" for g in ("perimeter", "big") for end in ENDS] \
            + both("small", "big")
        out[f"{GUARDS}::{t}"] = both(t, *ROLE)
        out[f"{EVERYTHING}::{t}"] = both(t, *ROLE, *RIVALS)
    for family, names in FAMILIES.items():
        out[f"the three primaries together::{family}"] = both(*names[:3])
        out[f"the three primaries {EVERYTHING}::{family}"] = both(*names[:3], *ROLE, *RIVALS)
    return out


def signed(fits, **extra) -> list:
    """The coefficients as rows in the study's sign: positive, the games say better than rated."""
    rows = []
    for (stage, run, model, column), value in fits.items():
        what, end = column.split("|")
        kind, trait = model.split("::")
        value = -value if end == "defense" else value
        rows.append(dict(**extra, stage=stage, run=run, model=kind, trait=trait, what=what, end=end, value=value,
                         scaled=value * fits.scale[(stage, run, model, column)]))
    return rows


def run_seasons(draws: int, fitted: list) -> None:
    from openrapm.data.designs import DesignCache
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = DesignCache(wd.config(), keep=3)
    tables = {s: raw_tables(s) for s in SEASONS}           # the careers are drawn over all nine seasons
    careers = lean.Careers(tables, TRAITS)
    permutations = careers.permutations(draws, SEED)
    print(f"tables and careers of {len(tables)} seasons, {len(careers.players):,} players "
          f"({time.time() - started:.0f}s)", flush=True)
    for season in fitted:
        if (OUT / f"real_{season}.parquet").exists() and (OUT / f"null_{season}.parquet").exists():
            print(f"  {season}: on disk", flush=True)
            continue
        data = lean.load_season(season, (), with_matchups=True)
        m36.add_parts(data, cache)
        fixed = [m09.fixed_of(fold) for fold in data.folds]
        assert all((f.ids == ids).all() for f, (ids, _, _) in zip(data.folds, tables[season]))
        raw = [t.to_numpy(float) for _, _, t in tables[season]]
        base = [t[list(NULL_NAMES)].to_numpy(float) for _, _, t in tables[season]]
        line = columns_from(lambda k, fold: raw[k], COLUMNS, fixed)
        fifths = fifth_columns(lambda k, fold: raw[k], fixed)

        def real_columns(k, fold):
            return line(k, fold) | fifths(k, fold)
        rows = signed(data.fit(real_columns, models(season > SEASONS[0]), stages=m36.PARTS), season=season)
        pd.DataFrame(rows).to_parquet(OUT / f"real_{season}.parquet", index=False)
        print(f"  {season}: the real fits ({time.time() - started:.0f}s)", flush=True)
        players = np.unique(np.concatenate([f.ids for f in data.folds]))
        null, fits = [], null_models()
        for draw, permutation in enumerate(permutations):
            donated = careers.donated(permutation, players, season)

            def shuffled(k, fold, donated=donated):
                values = base[k].copy()
                values[:, :len(TRAITS)] = donated.reindex(fold.ids).to_numpy(float)
                return values
            null += [r for r in signed(data.fit(columns_from(shuffled, NULL_NAMES, fixed), fits,
                                                stages=m36.NULL_PARTS), season=season, draw=draw)
                     if r["what"].split(".")[0] in TRAITS]
        pd.DataFrame(null).to_parquet(OUT / f"null_{season}.parquet", index=False)
        print(f"  {season}: done ({time.time() - started:.0f}s)", flush=True)


def summarize(real: pd.DataFrame, null: pd.DataFrame) -> pd.DataFrame:
    """lean.summarize's numbers, the shuffled copies looked up by key."""
    copies = dict(tuple(null.groupby(KEYS, sort=False))) if len(null) else {}
    rows = []
    for key, group in real.groupby(KEYS, sort=False):
        row = dict(zip(KEYS, key)) | lean.across_seasons(group.set_index("season").value)
        mine = copies.get(key)
        if mine is not None:
            means = mine.pivot(index="draw", columns="season", values="value").mean(axis=1).to_numpy()
            scaled = mine.pivot(index="draw", columns="season", values="scaled").mean(axis=1).to_numpy()
            row["shuffled_mean"], row["shuffled_spread"] = float(means.mean()), float(means.std(ddof=1))
            row["against_shuffled"] = (group.scaled.mean() - scaled.mean()) / scaled.std(ddof=1)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["in_standard_errors"] = table["mean"] / table["standard_error"]
    return table


def verdicts(table: pd.DataFrame) -> pd.DataFrame:
    """The registered rule for each trait on the defense target: all four margins in both width runs for the line
    over all players and the line among the perimeter defenders; 2 standard errors and 7 of 9 seasons for the fits
    beside who he guards and beside the box score."""
    rows = []
    part = table[(table.stage == "defense target") & (table.end == "defense")]
    for trait in TRAITS:
        for model in ("alone", GROUPS, GUARDS, EVERYTHING):
            what = trait + ".perimeter" if model == GROUPS else trait
            mine = part[(part.trait == trait) & (part.model == model) & (part.what == what)].set_index("run")
            copies = model in ("alone", GROUPS)
            high = all(mine.loc[run, "in_standard_errors"] > 2 and mine.loc[run, "seasons_above_0"] >= 7
                       and (not copies or mine.loc[run, "against_shuffled"] > 2) for run in lean.RUNS)
            low = all(mine.loc[run, "in_standard_errors"] < -2 and mine.loc[run, "seasons_above_0"] <= 2
                      and (not copies or mine.loc[run, "against_shuffled"] < -2) for run in lean.RUNS)
            rows.append(dict(trait=trait, model="among the perimeter defenders" if model == GROUPS else model,
                             role="primary" if trait in PRIMARY else "control" if trait == CONTROL else "secondary",
                             verdict="under-rated" if high else "over-rated" if low else "not established",
                             **{f"{run}: {name}": mine.loc[run, column] for run in lean.RUNS
                                for name, column in (("mean", "mean"), ("standard error", "standard_error"),
                                                     ("seasons above 0", "seasons_above_0"),
                                                     ("against shuffled", "against_shuffled"))}))
    return pd.DataFrame(rows)


def summary() -> None:
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 900)
    pd.set_option("display.max_colwidth", 70)
    real = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("real_*.parquet"))], ignore_index=True)
    null = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("null_*.parquet"))], ignore_index=True)
    real.to_csv(wd.OUT / "results_lean_seasons.csv", index=False)
    full = summarize(real, null)
    full.to_csv(wd.OUT / "results_lean.csv", index=False)
    short = {t: t.replace("matchup_", "").replace("_per100", "") for t in TRAITS}
    table = full.assign(trait=full.trait.replace(short),
                         what=table.what.str.replace("matchup_", "").str.replace("_per100", ""))
    print(f"seasons: {sorted(real.season.unique())}; shuffled copies: {null.draw.nunique()}")
    wide = real.pivot_table(index=["season", "run", "model", "trait", "what", "end"], columns="stage", values="value")
    gap = wide["as scored"] - wide["defense target"] - wide["three-point part"] - wide["free-throw part"]
    print(f"the split's largest gap, a season at a time: {gap.abs().max():.2e} over {len(gap):,} numbers")
    found = verdicts(full)
    found.to_csv(wd.OUT / "results_verdicts.csv", index=False)
    print("\n== the registered rule, the defense end on the defense target")
    print(found.assign(trait=found.trait.replace(short)).round(3).to_string(index=False))
    stages = ("defense target", "three-point part", "free-throw part", "as scored")
    for end, shown in (("defense", stages), ("offense", ("offense target", "as scored"))):
        for model in dict.fromkeys(table.model):
            part = table[(table.end == end) & (table.model == model) & table.stage.isin(shown)]
            if part.empty or (end == "offense" and model not in ("alone", "perimeter and big", "last season's")):
                continue
            print(f"\n== {end} end, {model}: points per 100 better than rated")
            wide = part.pivot_table(index=["run", "trait", "what"], columns="stage",
                                    values=["mean", "standard_error", "seasons_above_0", "against_shuffled"],
                                    sort=False, dropna=False)
            keep = [(s, k) for s in shown for k in ("mean", "standard_error", "seasons_above_0", "against_shuffled")
                    if (k, s) in wide.columns and wide[(k, s)].notna().any()]
            print(wide.reorder_levels([1, 0], axis=1)[keep].round(3).to_string())


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--only", type=int, default=0, help="fit this season alone, into results_lean_test/")
    args = parser.parse_args(argv)
    if args.only:
        global OUT
        OUT = wd.OUT / "results_lean_test"
    if not args.summary:
        with one_thread():
            run_seasons(args.draws, [args.only] if args.only else list(SEASONS))
    if not args.only:
        summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
