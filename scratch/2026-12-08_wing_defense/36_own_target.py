"""The stoppers' lean on the ratings' own targets, 2018-2026 (registered in notes/DECISIONS.md, 2026-12-08 12:51 PM).

The ratings are not fitted to the points as scored.  The offense rating's target counts each free throw at the
shooter's expected rate (points_with_expected_free_throws); the defense rating's target
(points_with_expected_opponent_threes_late_as_scored) also takes off three quarters of the opponents' three-point
makes over the shooters' own percentages.  Every lean of the study scores the ratings against the points as scored
(the held-back stints' y), so a trait tied to opponents' three-point makes shows up as a lean with the ratings right
on the target they were fitted to (the first reviewer's finding on the 30-season reads).

A stint at a time and exactly, the held-back miss splits into

  defense target     the defense target minus the two rating sums: what the defense rating was fitted to predict
  three-point part   the offense target minus the defense target: the opponents' three-point makes over the
                     shooters' rates that the defense target takes off
  free-throw part    the points as scored minus the offense target: made free throws minus the expected ones

and a lean as scored is the sum of its leans on the three.  The offense rating's own target is the first two
together ("offense target").  Refit on each part, both width runs:

  line        read 1 (09): attackers_guarded_self_creation_per100 and top_self_creator_guarded_share over all
              players, and standardized among the perimeter defenders and among the big men
  assignment  30: guarded alone, assignment alone, faced and assignment, and those beside starts and the box score
  fifths      32: the perimeter fifths against the middle fifth, by both measures
  test cases  19: one of the owner's 72 listed defenders on the floor, every stint

with shuffled copies of the line and of assignment on the defense target (the draws of 09 and 30), and the test
cases' control (another of his team's seven most-used playoff defenders, drawn as in 19) on the defense target.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/36_own_target.py [--draws=100]
    .venv/Scripts/python scratch/2026-12-08_wing_defense/36_own_target.py --summary

Writes outputs/wing_defense/own_target/real_<season>.parquet and null_<season>.parquet (a season on disk is
skipped), then own_target.csv and own_target_seasons.csv.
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


m09 = _load("matchup_lean", "09_matchup_lean.py")
m19 = _load("playoff_stoppers", "19_playoff_stoppers.py")
m30 = _load("floor_or_assignment", "30_floor_or_assignment.py")
m32 = _load("shape", "32_shape.py")

OFFENSE = "points_with_expected_free_throws"
DEFENSE = "points_with_expected_opponent_threes_late_as_scored"
PARTS = ("as scored", "defense target", "three-point part", "free-throw part", "offense target")
NULL_PARTS = ("defense target",)
SEASONS = range(2018, 2027)
OUT = wd.OUT / "own_target"
CREATION = "attackers_guarded_self_creation_per100"
SHARE = "top_self_creator_guarded_share"
LINE_TRAITS = (CREATION, SHARE)
KEYS = ["source", "stage", "run", "model", "trait", "what", "end"]


def add_parts(data, cache) -> None:
    """Adds each part of the held-back miss to the season as a stage of its own, with the shipped stage's free
    terms beside it."""
    designs = {name: cache.season(data.season, target)
               for name, target in (("pts", "pts"), ("offense", OFFENSE), ("defense", DEFENSE))}
    keys = [d.rows["stint"].to_numpy(np.int64) * 2 + d.rows["is_home_off"].to_numpy().astype(np.int64)
            for d in designs.values()]
    assert all((k == keys[0]).all() for k in keys[1:]), "the three designs do not share their rows"
    place = pd.Series(np.arange(len(keys[0])), index=keys[0])
    assert place.index.is_unique
    y = {name: np.asarray(d.y, float) for name, d in designs.items()}
    pieces = {name: [] for name in PARTS}
    for f in data.folds:
        g = f.stints
        at = place.reindex(g["stint"].to_numpy(np.int64) * 2 + g["is_home_off"].to_numpy().astype(np.int64))
        assert at.notna().all(), "a held-back stint has no row in the season's design"
        at = at.to_numpy(np.int64)
        pts, off, dfn = y["pts"][at], y["offense"][at], y["defense"][at]
        assert np.allclose(pts, g.y.to_numpy(float), atol=1e-2), "the design's rows do not match the held-back stints"
        sums = g.rating_sum_off.to_numpy(float) + g.rating_sum_def.to_numpy(float)
        values = {"as scored": pts - sums, "defense target": dfn - sums, "three-point part": off - dfn,
                  "free-throw part": pts - off, "offense target": off - sums}
        block = f.project(np.column_stack([values[name] for name in PARTS]))
        for j, name in enumerate(PARTS):
            pieces[name].append(block[:, j])
    for name in PARTS:
        data.y[name] = np.concatenate(pieces[name])
        data.free[name] = data.free["shipped"]
    assert np.allclose(data.y["as scored"], data.y["shipped"], atol=1e-2)


def line_models() -> dict:
    return {name: columns for name, columns in m09.models(True).items()
            if name.split("::")[0] in ("everyone", "perimeter and big") and name.split("::")[1] in LINE_TRAITS}


def assignment_rows(fits, **extra) -> list:
    return [dict(r, what=r["trait"]) for r in m30.signed(fits, **extra)]


def fifth_rows(fits, **extra) -> list:
    rows = []
    for (stage, run, model, column), value in fits.items():
        name, end = column.split("|")
        if name in ("small", "big"):
            continue
        measure, what = model.split("::")
        rows.append(dict(**extra, stage=stage, run=run, model=what, trait=measure, what=name.split(".", 1)[1],
                         end=end, value=-value if end == "defense" else value,
                         scaled=(-value if end == "defense" else value) * fits.scale[(stage, run, model, column)]))
    return rows


def case_columns(data, fixed, mine: pd.DataFrame, draws: int):
    """The listed players' columns, then one set of columns for each control draw, drawn as 19's `read` does."""
    teams = sorted(set().union(*[m19.playoff_teams(f) for f in data.folds]))
    chosen = set(mine.player_id)
    perimeter = m19.perimeter_players(data.folds, fixed)
    models = {name: columns for name, columns in m19.models(teams).items() if name.startswith("every stint")}
    real = m19.columns_from({"flag": chosen, "wing": chosen & perimeter}, fixed, teams)
    used = {}
    for row in mine.itertuples():
        poss = {}
        for f in data.folds:
            g = f.stints[(f.stints.playoffs == 1) & (f.stints.team_def == row.team_id)]
            for slot in lean.SLOTS["d"]:
                for player, w in g.groupby(slot).w.sum().items():
                    poss[player] = poss.get(player, 0.0) + w
        ranked = sorted(poss, key=poss.get, reverse=True)[:m19.ROTATION]
        used[row.team_id] = [p for p in ranked if p != row.player_id]
    wings = {row.team_id: [p for p in used[row.team_id] if p in perimeter]
             for row in mine.itertuples() if row.player_id in perimeter}
    rng = np.random.default_rng(m19.SEED + data.season)
    control = []
    for _ in range(draws):
        drawn = {int(rng.choice(used[team])) for team in used if used[team]}
        drawn_wings = {int(rng.choice(wings[team])) for team in wings if wings[team]}
        control.append(m19.columns_from({"flag": drawn, "wing": drawn_wings}, fixed, teams))
    return models, real, control


def run_seasons(draws: int, fitted: list) -> None:
    from openrapm.data.designs import DesignCache
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = DesignCache(wd.config(), keep=3)
    seasons = list(SEASONS)                     # the careers are drawn over all nine, whichever seasons are fitted
    tables = {s: m30.raw_tables(s, True) for s in seasons}
    careers30 = lean.Careers(tables, m30.STUDY)
    permutations30 = careers30.permutations(draws, m30.SEED)
    careers09 = lean.Careers(lean.career_tables(seasons, (), True), m09.TRAITS)
    permutations09 = careers09.permutations(draws, m09.SEED)
    cases = pd.read_csv(wd.OUT / "playoff_stoppers.csv")
    print(f"careers and tables of {len(seasons)} seasons ({time.time() - started:.0f}s)", flush=True)
    for season in fitted:
        if (OUT / f"real_{season}.parquet").exists() and (OUT / f"null_{season}.parquet").exists():
            print(f"  {season}: on disk", flush=True)
            continue
        data = lean.load_season(season, (), with_matchups=True)
        add_parts(data, cache)
        fixed = [m09.fixed_of(fold) for fold in data.folds]
        raw = [t for _, _, t in tables[season]]
        assert all((f.ids == ids).all() for f, (ids, _, _) in zip(data.folds, tables[season]))
        players = np.unique(np.concatenate([f.ids for f in data.folds]))
        real, null = [], []

        # the line of read 1
        models = line_models()
        columns = m09.columns_from(lambda k, fold: fold.players[list(m09.TRAITS)].to_numpy(float), fixed, True)
        real += [dict(r, source="line") for r in m09.signed(data.fit(columns, models, stages=PARTS), season=season)]
        for draw, permutation in enumerate(permutations09):
            donated = careers09.donated(permutation, players, season)
            shuffled = m09.columns_from(lambda k, fold, donated=donated: donated.reindex(fold.ids).to_numpy(float),
                                        fixed, False)
            null += [dict(r, source="line") for r in m09.signed(data.fit(shuffled, models, stages=NULL_PARTS),
                                                                season=season, draw=draw)]

        # who he guards or who he is on the floor against
        models = m30.models(True)
        columns = m30.columns_from(lambda k, fold: raw[k].to_numpy(float))
        real += [dict(r, source="assignment") for r in assignment_rows(data.fit(columns, models, stages=PARTS),
                                                                       season=season)]
        for draw, permutation in enumerate(permutations30):
            donated = careers30.donated(permutation, players, season)

            def shuffled(k, fold, donated=donated):
                values = raw[k].to_numpy(float).copy()
                values[:, :len(m30.STUDY)] = donated.reindex(fold.ids).to_numpy(float)
                return values
            null += [dict(r, source="assignment")
                     for r in assignment_rows(data.fit(m30.columns_from(shuffled), models, stages=NULL_PARTS),
                                              season=season, draw=draw) if r["trait"] in m30.STUDY]

        # the perimeter fifths
        faced = pd.read_parquet(wd.OUT / "faced" / f"{season}.parquet")
        fits = data.fit(m32.columns_of(season, faced, fixed), m32.models(), stages=PARTS)
        real += [dict(r, source="fifths") for r in fifth_rows(fits, season=season)]

        # the owner's test cases and their control
        mine = cases[cases.season == season]
        if len(mine):
            models, columns, control = case_columns(data, fixed, mine, draws)
            real += [dict(r, source="test cases") for r in m09.signed(data.fit(columns, models, stages=PARTS),
                                                                      season=season)]
            for draw, drawn in enumerate(control):
                null += [dict(r, source="test cases")
                         for r in m09.signed(data.fit(drawn, models, stages=NULL_PARTS), season=season, draw=draw)]
        pd.DataFrame(real).to_parquet(OUT / f"real_{season}.parquet", index=False)
        pd.DataFrame(null).to_parquet(OUT / f"null_{season}.parquet", index=False)
        print(f"  {season}: done ({time.time() - started:.0f}s)", flush=True)


def summary() -> None:
    pd.set_option("display.width", 280)
    pd.set_option("display.max_rows", 800)
    real = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("real_*.parquet"))], ignore_index=True)
    null = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("null_*.parquet"))], ignore_index=True)
    real.to_csv(wd.OUT / "own_target_seasons.csv", index=False)
    table = lean.summarize(real, null, KEYS)
    table.to_csv(wd.OUT / "own_target.csv", index=False)
    print(f"seasons: {sorted(real.season.unique())}")
    # the split adds up, a season at a time
    wide = real.pivot_table(index=["season", "source", "run", "model", "trait", "what", "end"], columns="stage",
                            values="value")
    gap = wide["as scored"] - wide["defense target"] - wide["three-point part"] - wide["free-throw part"]
    print(f"the split's largest gap, a season at a time: {gap.abs().max():.2e} over {len(gap):,} numbers")
    shown = {"line": lambda t: t.what.isin([CREATION, SHARE, CREATION + ".perimeter", SHARE + ".perimeter",
                                            CREATION + ".big"]),
             "assignment": lambda t: t.model.isin(["guarded alone", "assignment alone", "faced and assignment",
                                                   "faced and assignment beside starts",
                                                   "faced and assignment beside starts and the box score"])
             & t.trait.isin(m30.STUDY),
             "fifths": lambda t: t.model == "fifths",
             "test cases": lambda t: t.model == "every stint"}
    for end, stages in (("defense", ("as scored", "defense target", "three-point part", "free-throw part")),
                        ("offense", ("as scored", "offense target", "defense target", "three-point part",
                                     "free-throw part"))):
        for source, keep in shown.items():
            part = table[(table.source == source) & (table.end == end) & table.stage.isin(stages) & keep(table)]
            if part.empty:
                continue
            print(f"\n== {end}, {source}: points per 100 better than rated, by the part of the held-back miss")
            wide = part.pivot_table(index=["run", "model", "trait", "what"], columns="stage",
                                    values=["mean", "standard_error", "seasons_above_0"], sort=False, dropna=False)
            wide = wide.reorder_levels([1, 0], axis=1)[[(s, k) for s in stages
                                                        for k in ("mean", "standard_error", "seasons_above_0")]]
            print(wide.round(3).to_string())
    print("\n== defense target, against the shuffled copies (the test cases: against their control)")
    part = table[(table.stage == "defense target") & table.against_shuffled.notna()
                 & ((table.source == "test cases") | (table.end == "defense"))]
    part = part[(part.source != "line") | part.what.isin([CREATION, SHARE, CREATION + ".perimeter",
                                                          SHARE + ".perimeter"])]
    print(part.drop(columns=["stage"]).round(3).to_string(index=False))


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--only", type=int, default=0, help="fit this season alone, into own_target_test/")
    args = parser.parse_args(argv)
    if args.only:
        global OUT
        OUT = wd.OUT / "own_target_test"
    if not args.summary:
        with one_thread():
            run_seasons(args.draws, [args.only] if args.only else list(SEASONS))
    summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
