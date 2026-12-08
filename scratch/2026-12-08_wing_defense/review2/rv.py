"""Second adversarial review of the wing-defense study: shared loaders.  Reads the study's files only; writes only
under outputs/wing_defense/review2/."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
import lean  # noqa: E402
import wd  # noqa: E402

OUT = wd.OUT / "review2"
OUT.mkdir(parents=True, exist_ok=True)
SEASONS = tuple(range(2018, 2027))
GUARDED = "attackers_guarded_self_creation_per100_raw"
HEIGHT_GUARDED = "attackers_guarded_height_in_raw"
STARTS = "games_started_share"
BOX = ("steals_per100", "blocks_per100", "fouls_per100", "def_rebounds_per100", "height_in")
ROLE = ("self_creation_per100", "assists_per100_uncentred", "used_possessions_per100", "three_point_attempts_per100")
FILE_COLUMNS = (STARTS, *BOX, *ROLE, "team_possession_share", "team_id", "poss_def")
ENDS = ("offense", "defense")


def raw_tables(season: int) -> list:
    """[(ids, poss, table)] per fold in lean's fold order: the fold file's columns, the fold's matchup traits, and
    guarded, faced, assignment as 30_floor_or_assignment.py makes them (faced read from disk, never built here)."""
    faced = pd.read_parquet(wd.OUT / "faced" / f"{season}.parquet")
    matchup = lean.matchup_traits(season)
    parts = []
    for repeat in range(3):
        for fold in range(4):
            ids, poss, table = lean.fold_players(season, repeat, fold, FILE_COLUMNS, matchup)
            mine = faced[(faced.repeat == repeat) & (faced.fold == fold)].set_index("player_id").faced
            table = table.assign(faced=mine.reindex(table.index).to_numpy(float))
            table["guarded"] = table[GUARDED].to_numpy(float)
            table["assignment"] = table.guarded - table.faced
            parts.append((ids, poss, table))
    return parts


def load_season(season: int, keep=None) -> lean.Season:
    """lean.load_season, with an optional filter of the held-back stints (`keep(frame)` gives a boolean mask)."""
    m154 = lean.checks()
    stints = pd.read_parquet(lean.STINTS / f"stints_{season}.parquet")
    if keep is not None:
        stints = stints[keep(stints)]
    folds = []
    for (repeat, fold), group in stints.groupby(["repeat", "fold"], sort=True):
        group = group.reset_index(drop=True)
        w = group.w.to_numpy(float)
        ids, poss, table = lean.fold_players(season, int(repeat), int(fold), (), None)
        index = pd.Index(ids)
        where = {p: index.get_indexer(group[lean.SLOTS[p]].to_numpy(np.int64).ravel()).reshape(-1, 5)
                 for _, p in lean.ENDS}
        folds.append(lean.Fold(season, int(repeat), int(fold), w, m154.projector(m154.team_levels(group), w), where,
                               ids, poss, table, group))
    return lean.Season(season, folds)


def columns_from(z_of_fold, names):
    """columns_of_fold for Season.fit: `z_of_fold(k, fold)` gives players x len(names), already in the units wanted;
    each becomes the five's sum on both ends, named '<name>|<end>'."""
    def columns(k, fold):
        z = z_of_fold(k, fold)
        out = {}
        for end, p in lean.ENDS:
            sums = lean.lineup_sum(z, fold.where[p])
            for j, name in enumerate(names):
                out[f"{name}|{end}"] = sums[:, j]
        return out
    return columns


def both(*traits) -> list:
    return [f"{t}|{end}" for t in traits for end in ENDS]


def signed(fits, **extra) -> list:
    """Rows with the study's sign: positive = better than rated (defense coefficient flipped)."""
    rows = []
    for (stage, run, model, column), value in fits.items():
        trait, end = column.split("|")
        value = -value if end == "defense" else value
        rows.append(dict(**extra, stage=stage, run=run, model=model, trait=trait, end=end, value=value,
                         scaled=value * fits.scale[(stage, run, model, column)]))
    return rows


def across(frame: pd.DataFrame, keys: list) -> pd.DataFrame:
    rows = []
    for key, group in frame.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        v = group.sort_values("season").value.to_numpy(float)
        n = len(v)
        rows.append(dict(zip(keys, key)) | {"mean": v.mean(), "se": v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                                           "above0": int((v > 0).sum()), "seasons": n})
    table = pd.DataFrame(rows)
    table["in_se"] = table["mean"] / table["se"]
    return table


def quantile_flags(values: np.ndarray, poss: np.ndarray, member: np.ndarray, cuts: tuple) -> np.ndarray:
    """players x (len(cuts)+1) group flags by possession-weighted quantiles of `values` among the members with 60 or
    more possessions; a player with no value or outside `member` is in no group."""
    ok = member & np.isfinite(values)
    shown = ok & (poss >= lean.MIN_SHOWN)
    order = np.argsort(values[shown], kind="stable")
    v, w = values[shown][order], poss[shown][order]
    cum = np.cumsum(w) / w.sum()
    edges = [v[np.searchsorted(cum, c)] for c in cuts]
    group = np.searchsorted(np.array(edges), values, side="left")
    flags = np.zeros((len(values), len(cuts) + 1))
    flags[np.flatnonzero(ok), group[ok]] = 1.0
    return flags
