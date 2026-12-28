"""Experiment 156, reads 2 to 4 (notes/DECISIONS.md, "Experiment 156"): where the big men's defense is lost.

Read-only: held-back stints and held-back sets already on disk; no rating moves.

Words
    defense target, as scored, big men, perimeter fifths, lean, against the average player
                       as in scratch/2026-12-10_no_body/lean150.py, whose loaders are used
    own width          the fit's free terms are garbage time, the margin, both fives' playing time and the count of
                       stand-ins; no term lets the ratings' width move
    credit             the lean of the miss before a part of the rating is taken off, less the lean after.  With the
                       same free terms throughout the lean is linear in the miss, so the credits and the lean left
                       over add up to the lean with no defense rating at all, exactly
    the parts, in order
                       box score   the box-score prior (prior_raw_def)
                       Box Adj     the whole prior before its scale, less the box score (second_prior_raw_def)
                       scale       the prior's scale (prior_def)
                       +/-         what the season's games add (step 3)
                       shrink      step 4 (the shipped stage)

    .venv/Scripts/python scratch/2026-12-28_big_men/read156.py --copies 100
        writes outputs/bigmen156/read/*.csv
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
spec = importlib.util.spec_from_file_location("lean150", ROOT / "scratch" / "2026-12-10_no_body" / "lean150.py")
L = importlib.util.module_from_spec(spec)
sys.modules["lean150"] = L
spec.loader.exec_module(L)
lean, rv, p3, p4, wd = L.lean, L.rv, L.p3, L.p4, L.wd

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

BUILD = "poly152"
HOME = ROOT / "outputs" / "bigmen156"
OUT = HOME / "read"
ERAS = {"1997-2006": (1997, 2006), "2007-2016": (2007, 2016), "2017-2026": (2017, 2026), "all": (1997, 2026)}
FLAGS = ["pq1", "pq2", "pq4", "pq5", "bigflag"]
STEPS = ["none", "box", "box_adj", "scale", "step3", "shipped"]
CREDITS = {"box score": ("none", "box"), "Box Adj": ("box", "box_adj"), "prior's scale": ("box_adj", "scale"),
           "+/-": ("scale", "step3"), "shrink": ("step3", "shipped")}
SPLITS = {"playing time": "team_possession_share", "blocks": "blocks_per100"}
TRAITS = ("team_id", "team_possession_share", "blocks_per100", "height_in", "height_in_from_stats",
          "prior_raw_def", "second_prior_raw_def", "prior_def")
SEED = 20261228


def third(values: np.ndarray, poss: np.ndarray) -> np.ndarray:
    """1 for the players above the cut whose share of possessions is nearest a third; listed heights tie, so the cut
    falls between two heights."""
    ok = np.isfinite(values)
    shown = ok & (poss >= lean.MIN_SHOWN)
    levels = np.unique(values[shown])
    share = np.array([poss[shown & (values > v)].sum() for v in levels]) / poss[shown].sum()
    return (ok & (values > levels[np.argmin(np.abs(share - 1 / 3))])).astype(float)


def halves(values: np.ndarray, poss: np.ndarray, big: np.ndarray) -> np.ndarray:
    """players x 2: big men in the lower and in the upper half of `values`, cut at the possession-weighted middle."""
    return rv.quantile_flags(values, poss, big.astype(bool), (0.5,))


def part_sum(table: pd.DataFrame, column: str, where: np.ndarray) -> np.ndarray:
    """The defense five's summed part in points allowed; 0 for a player the set has no defense row for (six seasons
    have one such player, one offensive possession in the fit games and none on defense)."""
    return lean.lineup_sum(-np.nan_to_num(table[column].to_numpy(float))[:, None], where)[:, 0]


def load(season: int, cache, matchups: bool):
    """The season's folds with every miss the reads use, and each fold's trait table."""
    if matchups:
        tables = [t for _, _, t in rv.raw_tables(season)]
    else:
        tables = [lean.fold_players(season, r, f, TRAITS, None)[2] for r, f in p4.FOLD_ORDER]
    by_fold = dict(zip(p4.FOLD_ORDER, tables))
    designs = {"pts": cache.season(season, "pts"), "ft": cache.season(season, p3.FT), "def": cache.season(season, p3.DEF)}
    at = designs["pts"].rows.reset_index()
    place = pd.Series(at["index"].to_numpy(), index=pd.MultiIndex.from_arrays(
        [at["stint"].to_numpy(np.int64), at.is_home_off.to_numpy().astype(np.int64)]))
    data = rv.load_season(season)
    assert [(f.repeat, f.fold) for f in data.folds] == list(p4.FOLD_ORDER)
    pieces: dict = {}
    for fold in data.folds:
        g, table = fold.stints, by_fold[(fold.repeat, fold.fold)]
        assert (table.index.to_numpy() == fold.ids).all()
        key = pd.MultiIndex.from_arrays([g.stint.to_numpy(np.int64), g.is_home_off.to_numpy().astype(np.int64)])
        index = place.reindex(key).to_numpy()
        assert np.isfinite(index).all()
        index = index.astype(np.int64)
        so = g.rating_sum_off.to_numpy(float)
        sums = {"none": np.zeros(len(g)), "box": part_sum(table, "prior_raw_def", fold.where["d"]),
                "box_adj": part_sum(table, "second_prior_raw_def", fold.where["d"]),
                "scale": part_sum(table, "prior_def", fold.where["d"]),
                "step3": g.step3_sum_def.to_numpy(float), "shipped": g.rating_sum_def.to_numpy(float)}
        ys = {}
        for target, design in (("target", "def"), ("scored", "pts"), ("ft", "ft")):
            y = designs[design].y[index]
            for step in (STEPS if target != "ft" else ["shipped"]):
                ys[f"{target}|{step}"] = y - so - sums[step]
        block = fold.project(np.column_stack(list(ys.values())))
        for j, name in enumerate(ys):
            pieces.setdefault(name, []).append(block[:, j])
    for name, parts in pieces.items():
        data.y[name] = np.concatenate(parts)
        data.free[name] = data.free["shipped"]
    return data, by_fold


def flat(fits, season: int, **extra) -> list:
    rows = rv.signed(fits, season=season, **extra)
    for r in rows:
        r["target"], r["step"] = r.pop("stage").split("|")
    return rows


# ------------------------------------------------------------------------------------ reads 2 and 3, 2018-2026
def real_columns(by_fold):
    names = [*FLAGS, "low_playing time", "high_playing time", "low_blocks", "high_blocks"]

    def z(k, fold):
        table = by_fold[(fold.repeat, fold.fold)]
        groups = p4.perimeter_z(table, fold.poss)[:, 3:]
        cut = [halves(table[c].to_numpy(float), fold.poss, groups[:, 4]) for c in SPLITS.values()]
        return np.column_stack([groups, *cut])
    five = rv.columns_from(z, names)

    def columns(k, fold):
        out = five(k, fold)
        for end, _ in lean.ENDS:
            count = out[f"bigflag|{end}"]
            for n in (1, 2, 3):
                out[f"count{n}|{end}"] = (count >= n).astype(float)
        return out
    return columns


def nine_seasons(season: int, data, by_fold, copies: int, rng) -> tuple:
    stages = [n for n in data.y if "|" in n]
    models = {"groups": rv.both(*FLAGS), "count": rv.both("count1", "count2", "count3"),
              **{s: rv.both("pq1", "pq2", "pq4", "pq5", f"low_{s}", f"high_{s}") for s in SPLITS}}
    columns = real_columns(by_fold)
    real = flat(data.fit(columns, models, stages=stages), season)
    # how many big men a five has, by defensive possessions of the held-back stints
    count = np.concatenate([columns(k, f)["bigflag|defense"] for k, f in enumerate(data.folds)])
    shares = [dict(season=season, big_men=n, share=float(data.w[(count == n) if n < 3 else (count >= 3)].sum()
                                                         / data.w.sum())) for n in range(4)]
    # the shuffled copies: a donor's groups inside a team and playing-time bin; a donor's half among the big men
    tables = [(t.index.to_numpy(np.int64), f.poss, t) for f, t in zip(data.folds, by_fold.values())]
    players = p4.season_players(tables)
    flags = {}
    for fold in data.folds:
        table = by_fold[(fold.repeat, fold.fold)]
        flags[(fold.repeat, fold.fold)] = pd.DataFrame(p4.perimeter_z(table, fold.poss)[:, 3:], index=fold.ids)
    means = {s: pd.concat([t[c] for t in by_fold.values()]).groupby(level=0).mean() for s, c in SPLITS.items()}
    big_ids = players.index[players.group == "big"].to_numpy()
    null = []
    chunk = 10
    kept = ["target|none", "target|box_adj", "target|scale", "target|step3", "target|shipped", "scored|shipped"]
    for first in range(0, copies, chunk):
        draws = range(first, min(first + chunk, copies))
        maps = {d: p4.donors(players, "team x regular", rng) for d in draws}
        mixes = {d: {s: dict(zip(big_ids, rng.permutation(big_ids))) for s in SPLITS} for d in draws}

        def shuffled(k, fold, maps=maps, mixes=mixes):
            own = flags[(fold.repeat, fold.fold)]
            out = []
            for d in maps:
                out.append(np.nan_to_num(own.reindex(maps[d].reindex(fold.ids).to_numpy()).to_numpy(float)))
                for s in SPLITS:
                    donor = [mixes[d][s].get(p, p) for p in fold.ids]
                    out.append(halves(means[s].reindex(donor).to_numpy(float), fold.poss, own[4].to_numpy()))
            return np.column_stack(out)
        names = [f"{n}#{d}" for d in draws for n in (*FLAGS, *(f"{h}_{s}" for s in SPLITS for h in ("low", "high")))]
        base = rv.columns_from(shuffled, names)

        def with_real(k, fold, base=base, draws=draws):
            out = base(k, fold)
            groups = rv.columns_from(lambda k, f: flags[(f.repeat, f.fold)].to_numpy(), FLAGS)(k, fold)
            for end, _ in lean.ENDS:
                for n in ("pq1", "pq2", "pq4", "pq5"):
                    out[f"{n}|{end}"] = groups[f"{n}|{end}"]
                for d in draws:
                    for n in (1, 2, 3):
                        out[f"count{n}#{d}|{end}"] = (out[f"bigflag#{d}|{end}"] >= n).astype(float)
            return out
        chunk_models = {}
        for d in draws:
            chunk_models[f"groups#{d}"] = rv.both(*(f"{n}#{d}" for n in FLAGS))
            chunk_models[f"count#{d}"] = rv.both(*(f"count{n}#{d}" for n in (1, 2, 3)))
            for s in SPLITS:
                chunk_models[f"{s}#{d}"] = rv.both("pq1", "pq2", "pq4", "pq5", f"low_{s}#{d}", f"high_{s}#{d}")
        for row in flat(data.fit(with_real, chunk_models, stages=kept), season):
            if "#" in row["trait"] and row["end"] == "defense":
                row["trait"] = row["trait"].split("#")[0]
                row["model"], row["copy"] = row["model"].split("#")
                null.append(row)
    return real, shares, null


# ------------------------------------------------------------------------------------------- read 4, thirty seasons
def thirty_seasons(season: int, data, by_fold, matchups: bool) -> tuple:
    names = ["listed", "estimate"] + (["guarded"] if matchups else [])
    share = {n: [] for n in names}
    same = []

    def z(k, fold):
        table = by_fold[(fold.repeat, fold.fold)]
        out = [third(table.height_in.to_numpy(float), fold.poss), third(table.height_in_from_stats.to_numpy(float), fold.poss)]
        if matchups:
            out.append(p4.perimeter_z(table, fold.poss)[:, 7])
        for n, flag in zip(names, out):
            share[n].append(float((flag * fold.poss).sum() / fold.poss.sum()))
        same.append(float((out[0] * out[1] * fold.poss).sum() / (out[0] * fold.poss).sum()))
        return np.column_stack(out)
    stages = [n for n in data.y if "|" in n]
    rows = flat(data.fit(rv.columns_from(z, names), {n: rv.both(n) for n in names}, stages=stages), season)
    return rows, dict(season=season, listed_in_estimate=float(np.mean(same)), **{n: float(np.mean(v)) for n, v in share.items()})


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--copies", type=int, default=100)
    parser.add_argument("--seasons", type=L.parse_seasons, default=list(range(1997, 2027)))
    args = parser.parse_args(argv)
    from openrapm.data.designs import DesignCache
    started = time.time()
    stints = HOME / BUILD / "stints"
    L.extract(BUILD, args.seasons, stints)
    lean.STINTS, lean.fold_file, rv.FILE_COLUMNS = stints, L.fold_file_of(BUILD), TRAITS
    lean.checks().stop_on_stale_pieces(wd.config(), args.seasons)
    OUT.mkdir(parents=True, exist_ok=True)
    real, shares, null, era, sizes = [], [], [], [], []
    with one_thread():
        cache = DesignCache(wd.config(), keep=4)
        for season in args.seasons:
            matchups = season in rv.SEASONS
            data, by_fold = load(season, cache, matchups)
            rows, size = thirty_seasons(season, data, by_fold, matchups)
            era += rows
            sizes.append(size)
            if matchups:
                a, b, c = nine_seasons(season, data, by_fold, args.copies, np.random.default_rng(SEED + season))
                real, shares, null = real + a, shares + b, null + c
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    pd.DataFrame(real).to_csv(OUT / "groups_seasons.csv", index=False)
    pd.DataFrame(shares).to_csv(OUT / "big_men_per_five.csv", index=False)
    pd.DataFrame(era).to_csv(OUT / "eras_seasons.csv", index=False)
    pd.DataFrame(sizes).to_csv(OUT / "third_sizes.csv", index=False)
    if null:
        pd.DataFrame(null).to_parquet(OUT / "copies.parquet", index=False)
    print(f"done in {time.time() - started:.0f}s: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
