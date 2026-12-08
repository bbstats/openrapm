"""The held-back lean of any player trait, for the wing-defense study: do the games the ratings never saw say the
players who stand high in a trait are better, or worse, than their ratings?

The method is the Bias page's held-back read (scratch/2026-11-24_bias_heldback/heldback_lean.py), made to take any
trait, a trait read inside one group of players only, and a lean that is free to differ in a setting (the playoffs,
late in a close game, the attacking five holding its team's top creator).

Words
    held-back stints  outputs/wing_defense/stints/stints_<season>.parquet (05_extract.py): every stint of a game a fold
                      held back, both fives, with the ten players' ratings from that fold's fit games
    miss              a stint's points per 100 minus the ten players' ratings; "shipped" uses the whole rating after the
                      shrink, "prior" its prior part alone
    trait             a number per player from the fold's fit games only, put in standard deviations of the fold's
                      players with 60 or more offensive possessions, weighted by them; a player with no value counts 0
    lean              the weighted least-squares coefficient of the miss on a five's summed trait, the fold's team
                      levels fitted out of every column first.  Reported so that POSITIVE means the games say the
                      players high in the trait are BETTER than their ratings: on defense minus the coefficient of the
                      defense five's sum (the offense scored less than the ratings said), on offense the coefficient of
                      the offense five's sum.  Points per 100 for one standard deviation of one player
    width free        the free terms beside the trait: garbage time and the margin, both fives' playing time, the
                      count of stand-ins, and the two rating sums, their spreads, squares and product, so a lean is
                      not the ratings being too wide or too narrow
    own width         the same without the terms made from the ratings
    shuffled copy     check 154's career null: every player is handed another player's standing in the trait, season
                      by season along the donor's career, standardized again in the fold
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wd  # noqa: E402

CHECKS = wd.ROOT / "scripts" / "checks"
WITHIN = wd.ROOT / "outputs" / "within"
STINTS = wd.OUT / "stints"
FOLD_TRAITS = wd.OUT / "fold_traits"
MIN_SHOWN = 60
CONTEXT = ("is_gt", "margin", "margin_frem")
TIME = ("playing_time", "playing_time_def")
SHAPE = ("sum_off", "sum_def", "talent_spread_off", "talent_spread_def", "curve_off", "curve_def", "cross")
ALL_FREE = (*CONTEXT, *TIME, "stand_ins", *SHAPE)
RUNS = {"width free": ALL_FREE, "own width": (*CONTEXT, *TIME, "stand_ins")}
STAGES = {"shipped": ("rating_sum_off", "rating_sum_def"), "prior": ("prior_sum_off", "prior_sum_def")}
ENDS = (("offense", "o"), ("defense", "d"))
SLOTS = {p: [f"{p}{k}" for k in range(1, 6)] for _, p in ENDS}


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def checks():
    return _load("selfcreation_check", CHECKS / "154_self_creation.py")


def fold_file(season: int, repeat: int, fold: int) -> Path:
    name = f"players_{season}_r{repeat}_f{fold}.parquet"
    for folder in ("rd143_early", "rd143_within"):
        if (WITHIN / folder / name).exists():
            return WITHIN / folder / name
    raise FileNotFoundError(name)


def standardize(values: np.ndarray, poss: np.ndarray, member: np.ndarray | None = None) -> np.ndarray:
    """players x traits, each column in standard deviations of the shown players (60 or more offensive possessions, a
    value on file, inside `member` when given), weighted by their possessions.  A missing value, and a player outside
    `member`, count 0."""
    out = np.zeros(values.shape, dtype=float)
    inside = np.ones(len(values), dtype=bool) if member is None else member
    for j in range(values.shape[1]):
        ok = np.isfinite(values[:, j]) & inside
        shown = ok & (poss >= MIN_SHOWN)
        if shown.sum() < 2:
            continue
        w = poss[shown]
        centre = np.average(values[shown, j], weights=w)
        spread = np.sqrt(np.average((values[shown, j] - centre) ** 2, weights=w))
        out[ok, j] = (values[ok, j] - centre) / (spread if spread > 0 else 1.0)
    return out


def lineup_sum(z: np.ndarray, where: np.ndarray) -> np.ndarray:
    """stints x traits: the five's summed z, 0 for a player the fold has no row for."""
    picked = z[np.maximum(where, 0)]
    picked[where < 0] = 0.0
    return picked.sum(axis=1)


class Fits(dict):
    """{(stage, run, model, column): coefficient}, and beside it `.scale` with the same keys: one over the root of
    the coefficient's own diagonal entry of the inverse cross-product matrix.  A coefficient's sampling spread is the
    residual spread over that scale, so coefficient times scale has the same spread whatever the trait: it is the
    number to hold against shuffled copies, whose traits are unrelated to playing time, the rating sums and position
    and so leave more of the column free than the real trait does (the audit of 2026-12-08: the real coefficient is
    1.2 to 1.9 times noisier than a shuffled one)."""

    def __init__(self):
        super().__init__()
        self.scale = {}


@dataclass
class Fold:
    season: int
    repeat: int
    fold: int
    w: np.ndarray
    project: Callable
    where: dict                 # "o" and "d": stints x 5 places in `ids`, -1 for a player the fold has no row for
    ids: np.ndarray
    poss: np.ndarray            # offensive possessions in the fit games
    players: pd.DataFrame       # indexed by `ids`: the raw traits asked for
    stints: pd.DataFrame        # the fold's held-back stints, as extracted


@dataclass
class Season:
    """One season's folds with what every fit of the season shares: the weights, the projected miss and free terms of
    each stage, and their cross products."""
    season: int
    folds: list
    w: np.ndarray = field(init=False)
    y: dict = field(init=False)
    free: dict = field(init=False)

    def __post_init__(self):
        self.w = np.concatenate([f.w for f in self.folds])
        self.y, self.free = {}, {}
        for stage, (off, dfn) in STAGES.items():
            misses, frees = [], []
            for f in self.folds:
                g, w = f.stints, f.w
                so, sd = g[off].to_numpy(float), g[dfn].to_numpy(float)
                raw = {name: g[name].to_numpy(float) for name in (*CONTEXT, *TIME, "stand_ins", "talent_spread_off",
                                                                  "talent_spread_def")}
                co, cd = so - np.average(so, weights=w), sd - np.average(sd, weights=w)
                raw.update(sum_off=so, sum_def=sd, curve_off=co ** 2, curve_def=cd ** 2, cross=co * cd)
                misses.append(f.project((g.y.to_numpy(float) - so - sd)[:, None])[:, 0])
                frees.append(f.project(np.column_stack([raw[name] for name in ALL_FREE])))
            self.y[stage] = np.concatenate(misses)
            self.free[stage] = np.vstack(frees)

    def baseline(self, stage: str = "shipped") -> float:
        """The possession-weighted mean squared miss with team levels only: check 151's error."""
        return float(np.sum(self.w * self.y[stage] ** 2) / self.w.sum())

    def fit(self, columns_of_fold: Callable, models: dict, stages=("shipped",), runs=tuple(RUNS)) -> dict:
        """`Fits`: {(stage, run, model, column): coefficient} with each coefficient's scale beside it.
        `columns_of_fold(k, fold)` gives {name: one value per stint}, the same names in every fold; a model is a list
        of those names, fitted with the run's free terms."""
        names, blocks = None, []
        for k, f in enumerate(self.folds):
            columns = columns_of_fold(k, f)
            names = names or list(columns)
            blocks.append(f.project(np.column_stack([columns[name] for name in names])))
        x = np.vstack(blocks)
        place = {name: i for i, name in enumerate(names)}
        xw = x * self.w[:, None]
        xx = xw.T @ x
        out = Fits()
        for stage in stages:
            y, free = self.y[stage], self.free[stage]
            xy = xw.T @ y
            for run in runs:
                f = free[:, [ALL_FREE.index(name) for name in RUNS[run]]]
                fw = f * self.w[:, None]
                ff, fy, xf = fw.T @ f, fw.T @ y, xw.T @ f
                for model, columns in models.items():
                    m = [place[c] for c in columns]
                    gram = np.block([[xx[np.ix_(m, m)], xf[m]], [xf[m].T, ff]])
                    inverse = np.linalg.pinv(gram, hermitian=True)
                    coef = inverse @ np.concatenate([xy[m], fy])
                    spread = np.sqrt(np.maximum(np.diag(inverse)[:len(columns)], 1e-300))
                    for c, value, one in zip(columns, coef, spread):
                        out[(stage, run, model, c)] = float(value)
                        out.scale[(stage, run, model, c)] = float(1.0 / one)
        return out


def fold_players(season: int, repeat: int, fold: int, columns: tuple, matchup: pd.DataFrame | None) -> tuple:
    """(ids, offensive possessions, the raw traits indexed by ids): the fold file's columns as the mean of a player's
    two rows (as bias.player_stats), the matchup traits of 06_fold_traits.py joined on when given."""
    rows = pd.read_parquet(fold_file(season, repeat, fold), columns=["player_id", "side", "poss_off", *columns])
    by = rows.groupby("player_id")
    table = by[list(columns)].mean() if columns else pd.DataFrame(index=by.size().index)
    poss = by.poss_off.max().reindex(table.index)
    if matchup is not None:
        mine = matchup[(matchup.repeat == repeat) & (matchup.fold == fold)].set_index("player_id")
        table = table.join(mine.drop(columns=["repeat", "fold"]))
    return table.index.to_numpy(np.int64), poss.to_numpy(float), table


def matchup_traits(season: int) -> pd.DataFrame | None:
    path = FOLD_TRAITS / f"{season}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def load_season(season: int, columns: tuple = (), with_matchups: bool = False) -> Season:
    m154 = checks()
    stints = pd.read_parquet(STINTS / f"stints_{season}.parquet")
    matchup = matchup_traits(season) if with_matchups else None
    if with_matchups and matchup is None:
        raise FileNotFoundError(f"no fold traits for {season}: run 06_fold_traits.py")
    folds = []
    for (repeat, fold), group in stints.groupby(["repeat", "fold"], sort=True):
        group = group.reset_index(drop=True)
        w = group.w.to_numpy(float)
        ids, poss, table = fold_players(season, int(repeat), int(fold), columns, matchup)
        index = pd.Index(ids)
        where = {p: index.get_indexer(group[SLOTS[p]].to_numpy(np.int64).ravel()).reshape(-1, 5) for _, p in ENDS}
        folds.append(Fold(season, int(repeat), int(fold), w, m154.projector(m154.team_levels(group), w), where, ids,
                          poss, table, group))
    return Season(season, folds)


# ------------------------------------------------------------------------------------------------ the shuffled copy
class Careers:
    """Every player's standing in each trait, season by season: his possession-weighted mean over the season's folds,
    in standard deviations of the season's players weighted by their summed possessions.  `tables` is
    {season: [(ids, poss, players x traits raw) for each fold]}."""

    def __init__(self, tables: dict, traits: tuple):
        frames = []
        for season, parts in sorted(tables.items()):
            rows = []
            for ids, poss, raw in parts:
                values = raw[list(traits)].to_numpy(float)
                weight = np.where(np.isfinite(values), poss[:, None], 0.0)
                part = pd.DataFrame(np.nan_to_num(values) * weight, columns=list(traits))
                part[[f"w_{t}" for t in traits]] = weight
                rows.append(part.assign(player_id=ids))
            total = pd.concat(rows).groupby("player_id").sum()
            weights = total[[f"w_{t}" for t in traits]].to_numpy(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = total[list(traits)].to_numpy(float) / weights
            standing = np.full(mean.shape, np.nan)
            for j in range(len(traits)):
                ok = np.isfinite(mean[:, j]) & (weights[:, j] > 0)
                if ok.sum() < 2:
                    continue
                centre = np.average(mean[ok, j], weights=weights[ok, j])
                spread = np.sqrt(np.average((mean[ok, j] - centre) ** 2, weights=weights[ok, j]))
                standing[ok, j] = (mean[ok, j] - centre) / (spread if spread > 0 else 1.0)
            frames.append(pd.DataFrame(standing, columns=list(traits), index=total.index).assign(season=season)
                          .reset_index())
        table = pd.concat(frames, ignore_index=True).sort_values(["player_id", "season"], kind="stable")
        table["step"] = table.groupby("player_id").cumcount()
        self.traits = tuple(traits)
        self.players = np.sort(table.player_id.unique())
        self.place = pd.Index(self.players)
        self.step = {(p, s): k for p, s, k in table[["player_id", "season", "step"]].itertuples(index=False)}
        self.length = (table.groupby("player_id").step.max() + 1).reindex(self.players).to_numpy(int)
        grid = np.full((len(self.players), int(self.length.max()), len(traits)), np.nan)
        grid[self.place.get_indexer(table.player_id), table.step.to_numpy(int)] = table[list(traits)].to_numpy(float)
        self.values = grid

    def permutations(self, draws: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return np.array([rng.permutation(len(self.players)) for _ in range(draws)])

    def donated(self, permutation: np.ndarray, players: np.ndarray, season: int) -> pd.DataFrame:
        """players x traits: each player's donor's standing at the same step of the donor's career; missing where the
        donor has none."""
        place = self.place.get_indexer(players)
        step = np.array([self.step.get((p, season), 0) for p in players])
        donor = permutation[place]
        at = np.minimum(step, self.length[donor] - 1)
        return pd.DataFrame(self.values[donor, at], index=players, columns=list(self.traits))


def career_tables(seasons, columns: tuple, with_matchups: bool) -> dict:
    """What `Careers` reads: every fold's players and raw traits, without the stints."""
    out = {}
    for season in seasons:
        matchup = matchup_traits(season) if with_matchups else None
        parts = []
        for repeat in range(3):
            for fold in range(4):
                try:
                    parts.append(fold_players(season, repeat, fold, columns, matchup))
                except FileNotFoundError:
                    continue
        out[season] = parts
    return out


# --------------------------------------------------------------------------------------------------- the summaries
def across_seasons(values: pd.Series) -> dict:
    """The mean over the seasons, its standard error from the season-to-season spread, and the count above 0."""
    v = values.dropna().to_numpy(float)
    n = len(v)
    return {"mean": float(v.mean()) if n else np.nan,
            "standard_error": float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
            "seasons_above_0": int((v > 0).sum()), "seasons": n}


def summarize(real: pd.DataFrame, null: pd.DataFrame | None, keys: list) -> pd.DataFrame:
    """One row per key: the mean lean over the seasons, its standard error, the seasons above 0, and against the
    shuffled copies (their mean, their spread, and the real mean's distance from them in their spreads).  With a
    `scaled` column (coefficient times its scale, see `Fits`) the distance is taken on it, so the real and the
    shuffled numbers have the same sampling spread; without one it is taken on the coefficients themselves, which
    flatters the real one."""
    rows = []
    for key, group in real.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key)) | across_seasons(group.set_index("season").value)
        if null is not None and len(null):
            mine = null
            for name, value in zip(keys, key):
                mine = mine[mine[name] == value]
            if len(mine):
                means = mine.pivot(index="draw", columns="season", values="value").mean(axis=1).to_numpy()
                row["shuffled_mean"] = float(means.mean())
                row["shuffled_spread"] = float(means.std(ddof=1))
                column = "scaled" if "scaled" in mine.columns and "scaled" in group.columns else "value"
                scaled = mine.pivot(index="draw", columns="season", values=column).mean(axis=1).to_numpy()
                row["against_shuffled"] = ((group[column].mean() - scaled.mean()) / scaled.std(ddof=1)
                                           if scaled.std(ddof=1) > 0 else np.nan)
        rows.append(row)
    table = pd.DataFrame(rows)
    if len(table):
        table["in_standard_errors"] = table["mean"] / table["standard_error"]
    return table
