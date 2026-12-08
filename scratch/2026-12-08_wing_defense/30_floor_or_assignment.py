"""Is the stoppers' lean about who a defender guards, or about who he is on the floor against?

attackers_guarded_self_creation_per100 is high for two reasons: his minutes come against fives that hold a lot of
self-creation (a starter, playing against starters), and among the five attackers on the floor he is given the one
with the most.  Only the second is the stopper of the narrative.  Per fold, from the fold's fit games alone:

  faced       over his defensive possessions, the self_creation_per100 of the average attacker of the opposing five
              (every stint of the fit games; no matchup data, so 1997-2026)
  guarded     attackers_guarded_self_creation_per100_raw (06_fold_traits.py, 2018-2026)
  assignment  guarded minus faced: how much more self-creation he is given than the average defender of his fives

and two rivals for the lean: games_started_share (is it starters against the bench) and the box score's own inputs
(steals, blocks, fouls, defensive rebounds, height: is the trait standing in for a stat the rating credits wrongly).

    .venv/Scripts/python scratch/2026-12-08_wing_defense/30_floor_or_assignment.py [--draws=100]
    .venv/Scripts/python scratch/2026-12-08_wing_defense/30_floor_or_assignment.py --faced-only --first=1997

The first is 2018-2026 with every fit.  --faced-only fits faced and games_started_share alone, for any seasons, with
its shuffled copies drawn among those seasons' players (a donor with no matchup season would hand over an empty
guarded, so the two runs keep their own copies).

Writes outputs/wing_defense/faced/<season>.parquet (repeat, fold, player_id, faced) and real_<season>.parquet,
null_<season>.parquet under outputs/wing_defense/floor_or_assignment/ (or floor_or_assignment_all/ with
--faced-only); a season on disk is skipped.  --summary prints the tables from what is on disk.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402
from openrapm.data.ingest import played_phases  # noqa: E402

GUARDED = "attackers_guarded_self_creation_per100_raw"
STUDY = ("guarded", "faced", "assignment")
STARTS = "games_started_share"
BOX = ("steals_per100", "blocks_per100", "fouls_per100", "def_rebounds_per100", "height_in")
RIVALS = (STARTS, *BOX)
ALL = (*STUDY, *RIVALS)
HOME = [f"h{k}" for k in range(1, 6)]
AWAY = [f"a{k}" for k in range(1, 6)]
FACED = wd.OUT / "faced"
OUT = wd.OUT / "floor_or_assignment"
OUT_ALL = wd.OUT / "floor_or_assignment_all"
ENDS = ("offense", "defense")
SEED = 20261208
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))


def season_stints(season: int) -> pd.DataFrame:
    parts = [pd.read_parquet(wd.ROOT / f"data/stints/{season}_{phase}.parquet",
                             columns=["game_id", *HOME, *AWAY, "poss_h", "poss_a"])
             for phase in played_phases(season, wd.config())]
    stints = pd.concat(parts, ignore_index=True)
    return stints.assign(game_id=stints.game_id.astype(str))


def season_folds(season: int) -> pd.DataFrame:
    for folder in ("rd143_early", "rd143_within"):
        path = lean.WITHIN / folder / f"folds_{season}.parquet"
        if path.exists():
            folds = pd.read_parquet(path)
            folds.index = folds.index.astype(str)
            return folds
    raise FileNotFoundError(f"no folds for {season}")


def faced_of(stints: pd.DataFrame, creation: pd.Series) -> pd.Series:
    """player_id -> over his defensive possessions, the mean self-creation of the opposing five's average attacker.
    The away five defends the home team's possessions and the other way round."""
    home, away = stints[HOME].to_numpy(np.int64), stints[AWAY].to_numpy(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        of_home = np.nanmean(creation.reindex(home.ravel()).to_numpy(float).reshape(-1, 5), axis=1)
        of_away = np.nanmean(creation.reindex(away.ravel()).to_numpy(float).reshape(-1, 5), axis=1)
    who = np.concatenate([away.ravel(), home.ravel()])
    value = np.concatenate([np.repeat(of_home, 5), np.repeat(of_away, 5)])
    weight = np.concatenate([np.repeat(stints.poss_h.to_numpy(float), 5), np.repeat(stints.poss_a.to_numpy(float), 5)])
    ok = np.isfinite(value) & (weight > 0)
    sums = pd.DataFrame({"player_id": who[ok], "top": value[ok] * weight[ok], "bottom": weight[ok]}) \
        .groupby("player_id").sum()
    return sums.top / sums.bottom


def build_faced(season: int) -> pd.DataFrame:
    target = FACED / f"{season}.parquet"
    if target.exists():
        return pd.read_parquet(target)
    stints, folds = season_stints(season), season_folds(season)
    rows = []
    for repeat in range(folds.shape[1]):
        column = folds[f"r{repeat}"]
        for fold in sorted(column.unique()):
            fit = set(column.index[column != fold])
            players = pd.read_parquet(lean.fold_file(season, repeat, int(fold)),
                                      columns=["player_id", "side", "self_creation_per100"])
            creation = players[players.side == "O"].set_index("player_id").self_creation_per100.astype(float)
            faced = faced_of(stints[stints.game_id.isin(fit)], creation)
            rows.append(pd.DataFrame({"repeat": np.int8(repeat), "fold": np.int8(fold),
                                      "player_id": faced.index.to_numpy(np.int64), "faced": faced.to_numpy(float)}))
    table = pd.concat(rows, ignore_index=True)
    table.to_parquet(target, index=False)
    return table


def raw_tables(season: int, with_matchups: bool) -> list:
    """[(ids, poss, players x ALL raw)] for each fold of the season, in lean's fold order."""
    faced = build_faced(season)
    matchup = lean.matchup_traits(season) if with_matchups else None
    parts = []
    for repeat in range(3):
        for fold in range(4):
            try:
                ids, poss, table = lean.fold_players(season, repeat, fold, RIVALS, matchup)
            except FileNotFoundError:
                continue
            mine = faced[(faced.repeat == repeat) & (faced.fold == fold)].set_index("player_id").faced
            table = table.assign(faced=mine.reindex(table.index).to_numpy(float))
            table["guarded"] = table[GUARDED].to_numpy(float) if matchup is not None else np.nan
            table["assignment"] = table.guarded - table.faced
            parts.append((ids, poss, table[list(ALL)]))
    return parts


def columns_from(values_of_fold):
    def columns(k, fold):
        z = lean.standardize(values_of_fold(k, fold), fold.poss)
        out = {}
        for end, p in lean.ENDS:
            sums = lean.lineup_sum(z, fold.where[p])
            for j, trait in enumerate(ALL):
                out[f"{trait}|{end}"] = sums[:, j]
        return out
    return columns


def both(*traits) -> list:
    return [f"{t}|{end}" for t in traits for end in ENDS]


def models(with_matchups: bool) -> dict:
    out = {"faced alone": both("faced"), "starts alone": both(STARTS), "faced beside starts": both("faced", STARTS),
           "faced beside the box score": both("faced", *BOX)}
    if with_matchups:
        out |= {"guarded alone": both("guarded"), "assignment alone": both("assignment"),
                "faced and assignment": both("faced", "assignment"),
                "guarded beside starts": both("guarded", STARTS),
                "faced and assignment beside starts": both("faced", "assignment", STARTS),
                "guarded beside the box score": both("guarded", *BOX),
                "faced and assignment beside the box score": both("faced", "assignment", *BOX),
                "faced and assignment beside starts and the box score": both("faced", "assignment", STARTS, *BOX)}
    return out


def signed(fits, **extra) -> list:
    rows = []
    for (stage, run, model, column), value in fits.items():
        trait, end = column.split("|")
        value = -value if end == "defense" else value
        rows.append(dict(**extra, stage=stage, run=run, model=model, trait=trait, end=end, value=value,
                         scaled=value * fits.scale[(stage, run, model, column)]))
    return rows


def run_seasons(seasons, draws: int, faced_only: bool) -> None:
    started = time.time()
    out = OUT_ALL if faced_only else OUT
    FACED.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    have = {s: not faced_only and (lean.FOLD_TRAITS / f"{s}.parquet").exists() for s in seasons}
    tables = {s: raw_tables(s, have[s]) for s in seasons}
    print(f"raw tables of {len(tables)} seasons ({time.time() - started:.0f}s)", flush=True)
    one = pd.concat([t.assign(season=s) for s, parts in tables.items() for _, _, t in parts[:1]])
    print("correlations of the raw traits over players, one fold of every season:")
    print(one[list(STUDY) + [STARTS]].corr().round(2).to_string(), flush=True)
    careers = lean.Careers(tables, STUDY)
    permutations = careers.permutations(draws, SEED)
    for season in seasons:
        if (out / f"real_{season}.parquet").exists() and (out / f"null_{season}.parquet").exists():
            print(f"  {season}: on disk", flush=True)
            continue
        data = lean.load_season(season, ())
        raw = [t for _, _, t in tables[season]]
        assert all((f.ids == ids).all() for f, (ids, _, _) in zip(data.folds, tables[season]))
        fitted = models(have[season])
        real = columns_from(lambda k, fold: raw[k].to_numpy(float))
        rows = signed(data.fit(real, fitted, stages=tuple(lean.STAGES)), season=season)
        pd.DataFrame(rows).to_parquet(out / f"real_{season}.parquet", index=False)
        players = np.unique(np.concatenate([f.ids for f in data.folds]))
        null = []
        for draw, permutation in enumerate(permutations):
            donated = careers.donated(permutation, players, season)

            def shuffled(k, fold, donated=donated):
                values = raw[k].to_numpy(float).copy()
                values[:, :len(STUDY)] = donated.reindex(fold.ids).to_numpy(float)
                return values
            null += [r for r in signed(data.fit(columns_from(shuffled), fitted, stages=("shipped",)), season=season,
                                       draw=draw) if r["trait"] in STUDY]
        pd.DataFrame(null).to_parquet(out / f"null_{season}.parquet", index=False)
        print(f"  {season}: done ({time.time() - started:.0f}s)", flush=True)


def summary() -> None:
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 500)
    keys = ["stage", "run", "model", "trait", "end"]
    for label, folder, name in (("2018-2026, the seasons with matchup data", OUT, "nine"),
                                ("every season, faced and starts alone", OUT_ALL, "all")):
        files = sorted(folder.glob("real_*.parquet"))
        if not files:
            continue
        real = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        null = pd.concat([pd.read_parquet(p) for p in sorted(folder.glob("null_*.parquet"))], ignore_index=True)
        print(f"\n{label}: seasons {sorted(real.season.unique())}")
        table = lean.summarize(real, null, keys)
        if name == "all":
            for era, first, last in ERAS:
                means = real[(real.season >= first) & (real.season <= last)].groupby(keys, sort=False).value.mean()
                table[era] = [means.get(tuple(row), np.nan) for row in table[keys].itertuples(index=False)]
        table.to_csv(wd.OUT / f"floor_or_assignment_{name}.csv", index=False)
        real.to_csv(wd.OUT / f"floor_or_assignment_{name}_seasons.csv", index=False)
        for stage in lean.STAGES:
            for end in ("defense", "offense"):
                if stage == "prior" and end == "offense":
                    continue
                shown = table[(table.stage == stage) & (table.end == end)].drop(columns=["stage", "end"])
                print(f"\n== {label}: {end}, stage {stage}. Positive: the games say better than rated; points per "
                      f"100 for one player one standard deviation higher")
                print(shown.round(3).to_string(index=False))


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--first", type=int, default=2018)
    parser.add_argument("--last", type=int, default=2026)
    parser.add_argument("--faced-only", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)
    if not args.summary:
        with one_thread():
            run_seasons(list(range(args.first, args.last + 1)), args.draws, args.faced_only)
    summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
