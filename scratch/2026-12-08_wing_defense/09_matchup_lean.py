"""Reads 1 to 4 and the matchup half of Read 6 (notes/DECISIONS.md, "The wing defense problem"): do the held-back
games say the defenders who take the opposing top creator are better than their ratings?

Every trait is built from a fold's fit games alone (06_fold_traits.py), 2018-2026.  For each trait, padded as the
package pads it and unpadded (suffix _raw):

  everyone            the lean of the trait over all players
  perimeter and big   the trait standardized among the defenders who guard the small or the middle (0 for the rest)
                      and, beside it, among those who guard the big; each group's own level is free beside them
  playoffs            the lean free to differ on held-back playoff stints
  late and close      the lean free to differ on stints that start in the last five minutes of the fourth quarter or
                      in overtime with the margin within 5
  top creator on      the defense's lean free to differ when the attacking five holds its team's top creator
  star on             the same when the attacking five holds one of the league's 30 highest creators (self-created
                      shots per game in the fit games): every team has a top creator, few have a star

In a setting the two rating sums and the two playing-time terms have their own slopes as well (the playing-time ones
added after the audit of 2026-12-08: the defending five's summed share correlates +0.61 with its playing time, and
with one slope for playing time the "top creator on" difference read 0.06 to 0.11 too high on 2026); the fit as first
registered, without them, is kept beside it ("<setting> as registered").

and, for Read 6, the lean of the height of the attackers guarded as a line and as thirds.

Each on two stages (the shipped rating; its prior part alone, Read 2) and in both width runs.  Positive: the games say
those players are better than their ratings.  Points per 100 for one standard deviation of one player.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/09_matchup_lean.py [--draws=100] [--first=2018 --last=2026]

Writes outputs/wing_defense/matchup_lean/real_<season>.parquet and null_<season>.parquet (a season on disk is
skipped); --summary prints the tables from what is on disk.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

SHARE = "top_self_creator_guarded_share"
BASE = (SHARE, "top_self_creator_guarded_share_on_shared_floor", "attackers_guarded_self_creation_per100",
        "top_total_creator_guarded_share")
TRAITS = tuple(t + suffix for t in BASE for suffix in ("", "_raw"))
HEIGHT = "attackers_guarded_height_in"
SETTING_TRAITS = (SHARE, SHARE + "_raw", "attackers_guarded_self_creation_per100", SHARE + "_on_shared_floor")
SETTINGS = ("playoffs", "late", "top_on", "star_on")
STARS = 30
OUT = wd.OUT / "matchup_lean"
SEED = 20261208


def thirds(values: np.ndarray, poss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(guards the small, guards the big) flags by possession-weighted thirds of the height guarded; a player with no
    value is in neither."""
    ok = np.isfinite(values) & (poss > 0)
    order = np.argsort(values[ok], kind="stable")
    share = np.cumsum(poss[ok][order]) / poss[ok].sum()
    small, big = np.zeros(len(values)), np.zeros(len(values))
    index = np.flatnonzero(ok)[order]
    small[index[share <= 1 / 3]] = 1.0
    big[index[share > 2 / 3]] = 1.0
    return small, big


def settings_of(fold) -> dict:
    """One flag per stint for each setting."""
    g = fold.stints
    late = ((g.period >= 4) & (g.start_clock <= 300) & (g.margin_h.abs() <= 5)).to_numpy(float)
    lineup = g[lean.SLOTS["o"]].to_numpy(np.int64)
    volume = fold.players.self_creation_volume.reindex(lineup.ravel()).to_numpy(float).reshape(-1, 5)
    best_here = np.where(np.isfinite(volume), volume, -np.inf).max(axis=1)
    codes, _ = pd.factorize(g.game_id.astype(str) + "|" + g.team_off.astype(str))
    best = np.full(codes.max() + 1, -np.inf)
    np.maximum.at(best, codes, best_here)
    top_on = ((best_here >= best[codes]) & np.isfinite(best[codes])).astype(float)
    league = np.sort(fold.players.self_creation_volume.dropna().to_numpy(float))
    star_on = (best_here >= league[-STARS]).astype(float) if len(league) >= STARS else np.zeros(len(g))
    return {"playoffs": g.playoffs.to_numpy(float), "late": late, "top_on": top_on, "star_on": star_on}


def fixed_of(fold) -> dict:
    """What a fold's columns share between the real traits and every shuffled copy: the groups, the settings and the
    rating sums."""
    height = fold.players[HEIGHT].to_numpy(float)
    small, big = thirds(height, fold.poss)
    known = np.isfinite(height)
    return dict(small=small, big=big, perimeter=known & (big == 0), bigs=known & (big == 1),
                settings=settings_of(fold), sum_off=fold.stints.rating_sum_off.to_numpy(float),
                sum_def=fold.stints.rating_sum_def.to_numpy(float),
                time_off=fold.stints.playing_time.to_numpy(float),
                time_def=fold.stints.playing_time_def.to_numpy(float))


def columns_from(values_of_fold, fixed: list, with_height: bool):
    def columns(k, fold):
        raw = values_of_fold(k, fold)                       # players x TRAITS
        keep = fixed[k]
        z = lean.standardize(raw, fold.poss)
        z_perimeter = lean.standardize(raw, fold.poss, keep["perimeter"])
        z_big = lean.standardize(raw, fold.poss, keep["bigs"])
        flags = np.column_stack([keep["small"], keep["big"]])
        out = {}
        for end, p in lean.ENDS:
            where = fold.where[p]
            everyone, perimeter, bigs = (lineup_sum(v, where) for v in (z, z_perimeter, z_big))
            groups = lean.lineup_sum(flags, where)
            out[f"small|{end}"], out[f"big|{end}"] = groups[:, 0], groups[:, 1]
            for j, trait in enumerate(TRAITS):
                out[f"{trait}|{end}"] = everyone[:, j]
                out[f"{trait}.perimeter|{end}"] = perimeter[:, j]
                out[f"{trait}.big|{end}"] = bigs[:, j]
                if trait in SETTING_TRAITS:
                    for setting in SETTINGS:
                        out[f"{trait}.x.{setting}|{end}"] = everyone[:, j] * keep["settings"][setting]
        for setting in SETTINGS:
            flag = keep["settings"][setting]
            out[f"{setting}.flag"] = flag
            out[f"{setting}.sum_off"], out[f"{setting}.sum_def"] = flag * keep["sum_off"], flag * keep["sum_def"]
            out[f"{setting}.time_off"], out[f"{setting}.time_def"] = flag * keep["time_off"], flag * keep["time_def"]
        if with_height:
            zh = lean.standardize(fold.players[[HEIGHT, HEIGHT + "_raw"]].to_numpy(float), fold.poss)
            for end, p in lean.ENDS:
                sums = lean.lineup_sum(zh, fold.where[p])
                out[f"{HEIGHT}|{end}"], out[f"{HEIGHT}_raw|{end}"] = sums[:, 0], sums[:, 1]
        return out
    return columns


def lineup_sum(z, where):
    return lean.lineup_sum(z, where)


def models(with_height: bool) -> dict:
    out = {}
    ends = ("offense", "defense")
    groups = [f"{g}|{end}" for g in ("small", "big") for end in ends]
    for trait in TRAITS:
        out[f"everyone::{trait}"] = [f"{trait}|{end}" for end in ends]
        out[f"perimeter and big::{trait}"] = [f"{trait}.{g}|{end}" for g in ("perimeter", "big") for end in ends] \
            + groups
        if trait in SETTING_TRAITS:
            for setting in SETTINGS:
                # the playoffs' own level is one of the team levels fitted out of every column
                extra = [f"{setting}.sum_off", f"{setting}.sum_def"] + ([] if setting == "playoffs"
                                                                        else [f"{setting}.flag"])
                read = [f"{trait}|{end}" for end in ends] + [f"{trait}.x.{setting}|{end}" for end in ends] + extra
                out[f"{setting}::{trait}"] = read + [f"{setting}.time_off", f"{setting}.time_def"]
                out[f"{setting} as registered::{trait}"] = read
    if with_height:
        out["thirds::height guarded"] = groups
        out[f"everyone::{HEIGHT}"] = [f"{HEIGHT}|{end}" for end in ends]
        out[f"everyone::{HEIGHT}_raw"] = [f"{HEIGHT}_raw|{end}" for end in ends]
    return out


def signed(fits: dict, **extra) -> list:
    """The fitted coefficients as rows, in the study's sign (positive: the games say better than the rating); the
    settings' own levels and their rating-sum terms are left out."""
    rows = []
    for (stage, run, model, column), value in fits.items():
        if "|" not in column:
            continue
        what, end = column.split("|")
        kind, trait = model.split("::")
        value = -value if end == "defense" else value
        rows.append(dict(**extra, stage=stage, run=run, model=kind, trait=trait, what=what, end=end, value=value,
                         scaled=value * fits.scale[(stage, run, model, column)]))
    return rows


def run_seasons(seasons, draws: int) -> None:
    started = time.time()
    ready = [s for s in seasons if (lean.FOLD_TRAITS / f"{s}.parquet").exists()]
    careers = lean.Careers(lean.career_tables(ready, (), True), TRAITS)
    permutations = careers.permutations(draws, SEED)
    print(f"careers of {len(careers.players):,} players over {len(ready)} seasons ({time.time() - started:.0f}s)",
          flush=True)
    for season in ready:
        if (OUT / f"real_{season}.parquet").exists() and (OUT / f"null_{season}.parquet").exists():
            print(f"  {season}: on disk", flush=True)
            continue
        data = lean.load_season(season, (), with_matchups=True)
        fixed = [fixed_of(fold) for fold in data.folds]
        real = columns_from(lambda k, fold: fold.players[list(TRAITS)].to_numpy(float), fixed, True)
        rows = signed(data.fit(real, models(True), stages=tuple(lean.STAGES)), season=season)
        pd.DataFrame(rows).to_parquet(OUT / f"real_{season}.parquet", index=False)
        players = np.unique(np.concatenate([f.ids for f in data.folds]))
        null = []
        for draw, permutation in enumerate(permutations):
            donated = careers.donated(permutation, players, season)
            shuffled = columns_from(lambda k, fold: donated.reindex(fold.ids).to_numpy(float), fixed, False)
            null += signed(data.fit(shuffled, models(False), stages=("shipped",)), season=season, draw=draw)
        pd.DataFrame(null).to_parquet(OUT / f"null_{season}.parquet", index=False)
        print(f"  {season}: done ({time.time() - started:.0f}s)", flush=True)


def summary() -> None:
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 500)
    real = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("real_*.parquet"))], ignore_index=True)
    nulls = sorted(OUT.glob("null_*.parquet"))
    null = pd.concat([pd.read_parquet(p) for p in nulls], ignore_index=True) if nulls else None
    keys = ["stage", "run", "model", "trait", "what", "end"]
    table = lean.summarize(real, null, keys)
    table.to_csv(wd.OUT / "matchup_lean_summary.csv", index=False)
    real.to_csv(wd.OUT / "matchup_lean_seasons.csv", index=False)
    print(f"seasons: {sorted(real.season.unique())}")
    defense = table[table.end == "defense"].drop(columns="end")
    for stage in lean.STAGES:
        for kind in dict.fromkeys(defense.model):
            part = defense[(defense.stage == stage) & (defense.model == kind)].drop(columns=["stage", "model"])
            if len(part):
                print(f"\n== defense, stage {stage}, {kind}")
                print(part.round(3).to_string(index=False))
    print("\n== offense, stage shipped, everyone")
    part = table[(table.end == "offense") & (table.stage == "shipped") & (table.model == "everyone")]
    print(part.drop(columns=["stage", "model", "end"]).round(3).to_string(index=False))


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--first", type=int, default=2018)
    parser.add_argument("--last", type=int, default=2026)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.summary:
        with one_thread():
            run_seasons(range(args.first, args.last + 1), args.draws)
    summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
