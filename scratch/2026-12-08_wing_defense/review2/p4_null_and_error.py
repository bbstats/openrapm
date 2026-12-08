"""Review 2, probe 4: a harder null, the error bar, and the top against the bottom among perimeter defenders.

  harder nulls   the raw assignment handed around inside a bin, a season at a time, 100 copies a bin kind:
                   team x regular       among the regulars (1,500 or more possessions) of one team, and among its others
                   position x time      league-wide, among perimeter defenders or big men of one possession quarter
                   team x position      among one team's perimeter defenders, and among its big men
                 A copy keeps each bin's own values, so what a bin kind explains is in the copies too.
  error bar      resampling the games of a season, and the defending teams of a season, 1,000 times each, the team
                 levels held as fitted: the spread of one season's lean, and from it the nine-season mean's
  perimeter      the trait standardized among perimeter defenders, its positive and negative parts apart, and fifths

Both on the miss in points as scored and on the part of it the defense rating is fitted to (probe 3's target miss).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv  # noqa: E402
from rv import lean, wd  # noqa: E402
import p3_channels as p3  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

DRAWS, CHUNK, BOOT = 100, 25, 1000
SEED = 20261208
STAGES = ("miss", "target_miss", "three_part")
KINDS = ("team x regular", "position x time", "team x position")
FOLD_ORDER = [(r, f) for r in range(3) for f in range(4)]


def season_players(tables: list) -> pd.DataFrame:
    """One row per player of the season: his possessions (mean over folds), team (most common), and whether he is a
    big man (top third of the season's height guarded, weighted by possessions)."""
    rows = pd.concat([pd.DataFrame({"player_id": ids, "poss": poss, "team": t.team_id.to_numpy(),
                                    "held": t[rv.HEIGHT_GUARDED].to_numpy(float)}) for ids, poss, t in tables])
    by = rows.groupby("player_id")
    out = pd.DataFrame({"poss": by.poss.mean(), "team": by.team.agg(lambda v: v.mode().iloc[0] if v.notna().any() else -1),
                        "held": by.held.mean()})
    ok = out.held.notna() & (out.poss >= lean.MIN_SHOWN)
    order = out.held[ok].sort_values()
    cum = out.poss.reindex(order.index).cumsum() / out.poss[ok].sum()
    edge = order[cum >= 2 / 3].iloc[0]
    out["group"] = np.where(out.held.isna(), "unknown", np.where(out.held >= edge, "big", "perimeter"))
    quarter = pd.Series(0, index=out.index)
    shown = out.poss >= lean.MIN_SHOWN
    quarter[shown] = pd.qcut(out.poss[shown], 4, labels=False) + 1
    out["quarter"] = quarter
    out["regular"] = out.poss >= 1500
    return out


def bins_of(players: pd.DataFrame, kind: str) -> np.ndarray:
    if kind == "team x regular":
        return (players.team.astype(str) + "|" + players.regular.astype(str)).to_numpy()
    if kind == "position x time":
        return (players.group + "|" + players.quarter.astype(str)).to_numpy()
    return (players.team.astype(str) + "|" + players.group).to_numpy()


def donors(players: pd.DataFrame, kind: str, rng) -> pd.Series:
    """player -> the player whose assignment he is handed, a permutation inside each bin."""
    ids = players.index.to_numpy()
    donor = ids.copy()
    bins = bins_of(players, kind)
    for b in np.unique(bins):
        at = np.flatnonzero(bins == b)
        donor[at] = ids[rng.permutation(at)]
    return pd.Series(donor, index=ids)


def perimeter_z(table: pd.DataFrame, poss: np.ndarray) -> np.ndarray:
    raw = table.assignment.to_numpy(float)
    held = table[rv.HEIGHT_GUARDED].to_numpy(float)
    thirds = rv.quantile_flags(held, poss, np.ones(len(raw), dtype=bool), (1 / 3, 2 / 3))
    big = thirds[:, 2] == 1
    perimeter = np.isfinite(held) & ~big
    a = lean.standardize(raw[:, None], poss)[:, 0]
    ap = lean.standardize(raw[:, None], poss, perimeter)[:, 0]
    fifths = rv.quantile_flags(raw, poss, perimeter, (0.2, 0.4, 0.6, 0.8))
    return np.column_stack([a, np.maximum(ap, 0), np.minimum(ap, 0), fifths[:, [0, 1, 3, 4]], big.astype(float)])


PERIMETER_NAMES = ["a", "ap_pos", "ap_neg", "pq1", "pq2", "pq4", "pq5", "bigflag"]


def bootstrap(data, x: np.ndarray, rng) -> dict:
    """{(stage, block kind): B x 2 coefficients (offense, defense raw sign)} for the model 'assignment alone', run
    'width free', resampling whole games or whole defending teams of the season."""
    free = data.free["miss"][:, [lean.ALL_FREE.index(n) for n in lean.RUNS["width free"]]]
    z = np.column_stack([x, free])
    p = z.shape[1]
    games = np.concatenate([f.stints.game_id.to_numpy() for f in data.folds])
    teams = np.concatenate([f.stints.team_def.to_numpy() for f in data.folds])
    out = {}
    for kind, labels in (("games", games), ("defending teams", teams)):
        codes, _ = pd.factorize(labels)
        order = np.argsort(codes, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(codes[order]) > 0])
        n = len(starts)
        gram = np.zeros((n, p, p))
        step = 20000
        zs, ws, cs = z[order], data.w[order], codes[order]
        for a in range(0, len(zs), step):
            b = min(a + step, len(zs))
            outer = zs[a:b, :, None] * (zs[a:b] * ws[a:b, None])[:, None, :]
            np.add.at(gram, cs[a:b], outer)
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=BOOT).astype(float)
        inverses = np.linalg.pinv((counts @ gram.reshape(n, -1)).reshape(BOOT, p, p), hermitian=True)
        for stage in STAGES:
            y = data.y[stage]
            rhs = np.zeros((n, p))
            np.add.at(rhs, cs, zs * (ws * y[order])[:, None])
            coef = (inverses @ (counts @ rhs)[:, :, None])[:, :2, 0]
            out[(stage, kind)] = coef
    return out


def main() -> int:
    use_utf8()
    wd.low_priority()
    from openrapm.data.designs import DesignCache
    started = time.time()
    rng = np.random.default_rng(SEED)
    real, null, boots = [], [], []
    with one_thread():
        cache = DesignCache(wd.config(), keep=4)
        for season in rv.SEASONS:
            tables = rv.raw_tables(season)
            by_fold = dict(zip(FOLD_ORDER, tables))
            designs = {"pts": cache.season(season, "pts"), "ft": cache.season(season, p3.FT),
                       "def": cache.season(season, p3.DEF)}
            at = designs["pts"].rows.reset_index()
            place = pd.Series(at["index"].to_numpy(), index=pd.MultiIndex.from_arrays(
                [at["stint"].to_numpy(np.int64), at.is_home_off.to_numpy().astype(np.int64)]))
            data = rv.load_season(season)
            pieces = {name: [] for name in STAGES}
            league = {"p2": 0.5, "p3": 0.36, "pf": 0.78}       # the channels are not read here
            for fold in data.folds:
                g = fold.stints
                key = pd.MultiIndex.from_arrays([g.stint.to_numpy(np.int64), g.is_home_off.to_numpy().astype(np.int64)])
                comp = p3.components(g, place.reindex(key).to_numpy().astype(np.int64), designs, league)
                block = fold.project(np.column_stack([comp[name] for name in STAGES]))
                for j, name in enumerate(STAGES):
                    pieces[name].append(block[:, j])
            for name in STAGES:
                data.y[name] = np.concatenate(pieces[name])
                data.free[name] = data.free["shipped"]
            # the real fits
            columns = rv.columns_from(lambda k, fold: perimeter_z(by_fold[(fold.repeat, fold.fold)][2], fold.poss),
                                      PERIMETER_NAMES)
            models = {"assignment alone": rv.both("a"),
                      "perimeter top or bottom": rv.both("ap_pos", "ap_neg", "bigflag"),
                      "perimeter fifths": rv.both("pq1", "pq2", "pq4", "pq5", "bigflag")}
            real += rv.signed(data.fit(columns, models, stages=STAGES), season=season)
            # the error bar
            x = np.vstack([f.project(np.column_stack([columns(k, f)[c] for c in ("a|offense", "a|defense")]))
                           for k, f in enumerate(data.folds)])
            for (stage, kind), coef in bootstrap(data, x, rng).items():
                boots.append(dict(season=season, stage=stage, blocks=kind, offense_sd=coef[:, 0].std(ddof=1),
                                  defense_sd=coef[:, 1].std(ddof=1), total_sd=(coef[:, 0] - coef[:, 1]).std(ddof=1),
                                  defense_mean=-coef[:, 1].mean()))
            # the harder nulls
            players = season_players(tables)
            raw_by_fold = [pd.Series(t.assignment.to_numpy(float), index=ids) for ids, _, t in tables]
            for kind in KINDS:
                for first in range(0, DRAWS, CHUNK):
                    maps = [donors(players, kind, rng) for _ in range(CHUNK)]

                    def shuffled(k, fold, maps=maps):
                        source = raw_by_fold[FOLD_ORDER.index((fold.repeat, fold.fold))]
                        values = np.column_stack([source.reindex(m.reindex(fold.ids).to_numpy()).to_numpy(float)
                                                  for m in maps])
                        return lean.standardize(values, fold.poss)
                    names = [f"d{first + j}" for j in range(CHUNK)]
                    fits = data.fit(rv.columns_from(shuffled, names), {n: rv.both(n) for n in names},
                                    stages=("miss", "target_miss"))
                    null += [r | {"kind": kind} for r in rv.signed(fits, season=season)]
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    real, null, boots = pd.DataFrame(real), pd.DataFrame(null), pd.DataFrame(boots)
    real.to_csv(rv.OUT / "p4_real_seasons.csv", index=False)
    null.to_parquet(rv.OUT / "p4_null.parquet", index=False)
    boots.to_csv(rv.OUT / "p4_bootstrap.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 600)

    print("\n== the real fits: positive = better than rated")
    table = rv.across(real, ["stage", "run", "model", "trait", "end"])
    print(table[(table.run == "width free") & (table.end == "defense")].drop(columns=["run", "end"]).round(3)
          .to_string(index=False))
    print(table[(table.run == "width free") & (table.end == "offense") & (table.stage != "three_part")]
          .drop(columns=["run"]).round(3).to_string(index=False))

    print("\n== the harder nulls, model 'assignment alone': the real nine-season mean against 100 copies")
    base = real[real.model == "assignment alone"]
    rows = []
    for (kind, stage, run, end), group in null.groupby(["kind", "stage", "run", "end"], sort=False):
        mine = base[(base.stage == stage) & (base.run == run) & (base.end == end)]
        for column in ("value", "scaled"):
            copies = group.pivot(index="model", columns="season", values=column).mean(axis=1).to_numpy()
            rows.append(dict(kind=kind, stage=stage, run=run, end=end, on=column, real=mine[column].mean(),
                             copies_mean=copies.mean(), copies_spread=copies.std(ddof=1),
                             against=(mine[column].mean() - copies.mean()) / copies.std(ddof=1),
                             copies_at_or_above=int((copies >= mine[column].mean()).sum())))
    out = pd.DataFrame(rows)
    out.to_csv(rv.OUT / "p4_null_summary.csv", index=False)
    shown = out[(out.on == "value")].drop(columns=["on"])
    print(shown.round(3).to_string(index=False))
    print("\n   the same on coefficient x scale (the study's like-for-like number), defense only")
    print(out[(out.on == "scaled") & (out.end == "defense")][["kind", "stage", "run", "against", "copies_at_or_above"]]
          .round(2).to_string(index=False))

    print("\n== the error bar of the nine-season mean, model 'assignment alone', run 'width free'")
    season_spread = rv.across(base[base.run == "width free"], ["stage", "end"])
    for stage in STAGES:
        for kind in ("games", "defending teams"):
            part = boots[(boots.stage == stage) & (boots.blocks == kind)]
            row = {end: np.sqrt((part[f"{end}_sd"] ** 2).sum()) / len(part) for end in ("offense", "defense", "total")}
            spread = season_spread[season_spread.stage == stage].set_index("end").se
            print(f"  {stage:>12}, resampling {kind:>15}: defense {row['defense']:.3f} (season spread "
                  f"{spread['defense']:.3f}), offense {row['offense']:.3f} (season spread {spread['offense']:.3f}), "
                  f"offense + defense {row['total']:.3f}; one season's defense lean has a spread of "
                  f"{part.defense_sd.mean():.3f}")
    wide = base[(base.run == "width free") & (base.stage == "miss")].pivot(index="season", columns="end", values="value")
    print(f"  the nine seasons' own spread of the defense lean: {wide.defense.std(ddof=1):.3f}")
    print(f"\ndone in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
