"""Experiment 154 (notes/DECISIONS.md, "Experiment 154"): off-court plus-minus offered to Box Adj, read from the saved
per-player sums (outputs/second_prior/est151a_players), nothing built.

    .venv/Scripts/python scratch/2026-12-27_offcourt/offcourt.py build     # each season's sums with the new columns
    .venv/Scripts/python scratch/2026-12-27_offcourt/offcourt.py score     # the arms, each rated season's errors
    .venv/Scripts/python scratch/2026-12-27_offcourt/offcourt.py read      # the tables and the rule

`build` writes outputs/direct/offcourt154/sums_<season>.npz (and _Q.npy) over

    [today's line before its pairs, 122 | offense's 1,830 pairs | defense's 1,830 pairs | NEW | NEW shuffled]
    NEW = [off-court O | off-court D | its 61 pairs O | its 61 pairs D]

and the share of off-court plus-minus a straight line on the end's 60 inputs carries, set by set (`r2.csv`).  A season
already written is skipped, in both steps.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24_trees_on_line"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-26_quiet_pairs"))
import trees  # noqa: E402
from trees import F, K, LINE, MATCHUPS, NAMES, SEASONS, SIDES  # noqa: E402

from openrapm import rating_line, second_prior as sp  # noqa: E402
from openrapm.data import second_prior_files as files  # noqa: E402

OUT = Path("outputs/direct/offcourt154")
PLAYERS = Path("outputs/second_prior/est151a_players")
WITHIN = Path("outputs/within")
P = len(sp.PRODUCT_NAMES)
FIRST, SECOND = np.array(sp.PRODUCT_PAIRS).T
CAP, PAIR_STRENGTH, PENALTY, HALF_LIFE = sp.PRODUCT_CAP, sp.PRODUCT_PENALTY, 1e-4, 8.0
NEW = 2 + 2 * (K + 1)                       # off-court on each end and its pairs on each end
BASE = LINE + 2 * P                         # today's line with its pairs
TOTAL = BASE + 2 * NEW
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))


def new_columns(shuffled: bool) -> dict:
    """Positions of the new columns in the sums: {"off O", "off D", "pairs O", "pairs D"}."""
    at = BASE + (NEW if shuffled else 0)
    return {"off O": np.array([at]), "off D": np.array([at + 1]),
            "pairs O": at + 2 + np.arange(K + 1), "pairs D": at + 2 + K + 1 + np.arange(K + 1)}


def unit(values: np.ndarray) -> np.ndarray:
    """At mean 0 and standard deviation 1 over the rows, held inside +-CAP, column by column (second_prior.with_products)."""
    spread = values.std(axis=0)
    return np.clip((values - values.mean(axis=0)) / np.where(spread > 1e-9, spread, 1.0), -CAP, CAP)


def off_court(season: int, repeat: int, fold: int) -> pd.Series:
    """player_id -> off-court plus-minus per 100 from the set's fit games, the mean of his two rows."""
    name = f"players_{season}_r{repeat}_f{fold}.parquet"
    path = next(WITHIN / folder / name for folder in ("est151a_base_early", "est151a_base_within")
                if (WITHIN / folder / name).exists())
    rows = pd.read_parquet(path, columns=["player_id", "off_court_scored_per100", "off_court_allowed_per100"])
    rates = rows.groupby("player_id").mean()
    return rates.off_court_scored_per100 - rates.off_court_allowed_per100


def r_squared(y: np.ndarray, X: np.ndarray, w: np.ndarray) -> float:
    """Share of y's spread, weighted by w, a straight line on X carries."""
    keep = np.isfinite(y) & (w > 0)
    y, X, w = y[keep], X[keep], w[keep]
    design = np.column_stack([np.ones(len(y)), X[:, X.std(axis=0) > 1e-9]])
    root = np.sqrt(w)
    beta = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
    mean = np.average(y, weights=w)
    return 1.0 - float(np.sum(w * (y - design @ beta) ** 2) / np.sum(w * (y - mean) ** 2))


def givers(season: int, paths: list) -> dict:
    """For each end, player_id -> the player whose value he is handed in the shuffled copy, the same in all 12 sets."""
    out = {}
    for half, side in enumerate(SIDES):
        everyone = np.unique(np.concatenate([np.load(path)[f"ids_{side}"] for path in paths]))
        order = np.random.default_rng(154_000 + 2 * season + half).permutation(everyone)
        out[side] = dict(zip(everyone, order))
    return out


def build_season(season: int) -> list:
    paths = sorted(PLAYERS.glob(f"{season}_r*_f*.npz"))
    assert len(paths) == 12, (season, len(paths))
    hand = givers(season, paths)
    total, shares = None, []
    for path in paths:
        repeat, fold = (int(part[1:]) for part in path.stem.split("_")[1:])
        one = trees.Set(path, season)
        with np.load(path) as data:
            poss = {side: pd.DataFrame(data[f"team_poss_{side}"][:, [0, 2]], columns=["player_id", "poss"])
                    .assign(player_id=lambda f: f.player_id.astype(np.int64)).groupby("player_id").poss.sum()
                    for side in SIDES}
        value = off_court(season, repeat, fold)
        Z = np.zeros((len(one.b), TOTAL - LINE))
        rows = {"O": slice(0, one.n_side["O"]), "D": slice(one.n_side["O"], len(one.b))}
        for half, side in enumerate(SIDES):
            ids = one.ids[side]
            X = one.X[side]
            Z[rows[side], half * P:(half + 1) * P] = \
                sp.with_products(pd.DataFrame(X, columns=NAMES))[sp.PRODUCT_NAMES].to_numpy()
            mine = value.reindex(ids).to_numpy()
            shares.append(dict(season=season, repeat=repeat, fold=fold, side=side,
                               r2=r_squared(mine, X, poss[side].reindex(ids).fillna(0).to_numpy()),
                               missing=int(np.isnan(mine).sum()), players=len(ids)))
            at = {pid: k for k, pid in enumerate(ids)}
            handed = np.array([mine[at[hand[side][pid]]] if hand[side][pid] in at else np.nan for pid in ids])
            inputs = unit(X)
            for shuffled, raw in ((False, mine), (True, handed)):
                filled = np.where(np.isfinite(raw), raw, np.nanmean(raw))
                u = unit(filled[:, None])[:, 0]
                where = {k: v - LINE for k, v in new_columns(shuffled).items()}
                Z[rows[side], where[f"off {side}"][0]] = u
                Z[rows[side], where[f"pairs {side}"]] = np.column_stack([inputs * u[:, None], u * u])
        part = trees.with_columns(one, Z)
        total = part if total is None else total + part
    path = OUT / f"sums_{season}.npz"
    np.save(path.with_name(f"sums_{season}_Q.npy"), total.Q)
    np.savez(path, c=total.c, yy=total.yy, sw=total.sw)
    return shares


def read_sums(season: int) -> rating_line.RatingSums:
    path = OUT / f"sums_{season}.npz"
    with np.load(path) as data:
        return rating_line.RatingSums(Q=np.load(path.with_name(f"sums_{season}_Q.npy"), mmap_mode="r"),
                                      c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))


def poly_order() -> np.ndarray:
    """poly152_line's columns [F | O inputs | O pairs | D inputs | D pairs] as positions in these sums."""
    return np.concatenate([np.arange(F), np.arange(F, F + K), LINE + np.arange(P), np.arange(F + K, LINE),
                           LINE + P + np.arange(P)])


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    order = poly_order()
    for season in SEASONS:
        if (OUT / f"sums_{season}.npz").exists():
            continue
        shares = build_season(season)
        pd.DataFrame(shares).to_csv(OUT / f"r2_{season}.csv", index=False)
        mine, poly = read_sums(season), files.read_rating_sums(files.rating_sums_path(Path("outputs/second_prior/poly152_line"),
                                                                                         season))
        gap = np.abs(np.asarray(mine.Q[np.ix_(order, order)]) - np.asarray(poly.Q)).max() / np.abs(np.asarray(poly.Q)).max()
        gap_c = np.abs(mine.c[order] - poly.c).max() / np.abs(poly.c).max()
        print(f"{season}: built in {time.time() - started:.0f} s; today's line's columns against poly152_line, largest "
              f"relative gap Q {gap:.1e}, c {gap_c:.1e}", flush=True)
        assert gap < 1e-6 and gap_c < 1e-6, "the sums are not today's line's"


def left_out(season: int) -> np.ndarray:
    """What a season before the matchup box scores is solved without: both matchup inputs on each end and every pair with
    either, old and new, shuffled too (second_prior.missing_columns' rule)."""
    if season >= trees.FIRST_MATCHUPS:
        return np.array([], dtype=int)
    with_matchup = np.flatnonzero(np.isin(FIRST, MATCHUPS) | np.isin(SECOND, MATCHUPS))
    out = []
    for half, side in enumerate(SIDES):         # offense's are 0 in every season; the package leaves both ends out
        out += [F + half * K + np.array(MATCHUPS), LINE + half * P + with_matchup]
        out += [new_columns(shuffled)[f"pairs {side}"][MATCHUPS] for shuffled in (False, True)]
    return np.concatenate(out).astype(int)


def solve(total: rating_line.RatingSums, columns: np.ndarray) -> np.ndarray:
    """Weights on `columns`, each put at one standard deviation; a pair, old or new, held at 3.2 times today's pairs in
    the solve / 1,000, every other column at the line's penalty."""
    square = np.diag(total.Q)[columns] / total.sw
    at = columns[square > rating_line.NO_SPREAD]
    scale = 1.0 / np.sqrt(np.diag(total.Q)[at] / total.sw)
    pair = (at >= LINE) & ~np.isin(at, np.concatenate([new_columns(s)[f"off {e}"] for s in (False, True) for e in SIDES]))
    count = int(((at >= LINE) & (at < BASE)).sum())
    gram = np.asarray(total.Q[np.ix_(at, at)]) * np.outer(scale, scale) / total.sw
    gram[np.diag_indices_from(gram)] += np.where(pair, PAIR_STRENGTH * count / 1000.0, PENALTY)
    weights = np.zeros(TOTAL)
    weights[at] = cho_solve(cho_factor(gram, overwrite_a=True, check_finite=False), total.c[at] * scale / total.sw) * scale
    return weights


def arms() -> dict:
    out = {"today": np.arange(BASE)}
    for shuffled in (False, True):
        new, tag = new_columns(shuffled), " shuffled" if shuffled else ""
        out[f"alone, defense{tag}"] = np.concatenate([np.arange(BASE), new["off D"]])
        out[f"with pairs, defense{tag}"] = np.concatenate([np.arange(BASE), new["off D"], new["pairs D"]])
        out[f"with pairs, both ends{tag}"] = np.concatenate([np.arange(BASE), new["off O"], new["off D"], new["pairs O"],
                                                             new["pairs D"]])
    return out


def score() -> None:
    started = time.time()
    sums = {s: read_sums(s) for s in SEASONS}
    every = arms()
    for rated in SEASONS:
        path = OUT / f"errors_{rated}.npz"
        if path.exists():
            continue
        total = None
        for other in SEASONS:
            if abs(other - rated) > 1:
                part = sums[other]
                part = rating_line.RatingSums(np.asarray(part.Q), part.c, part.yy, part.sw).scaled(
                    sp.season_weight(other, rated, HALF_LIFE))
                total = part if total is None else total + part
        test = sums[rated]
        Q = np.asarray(test.Q)
        out = left_out(rated)
        errors, weights = {}, {}
        for name, columns in every.items():
            w = solve(total, np.setdiff1d(columns, out))
            errors[name] = float((test.yy - 2.0 * w @ test.c + w @ Q @ w) / test.sw)
            weights[name] = w[np.concatenate([new_columns(False)["off O"], new_columns(False)["off D"],
                                              new_columns(True)["off O"], new_columns(True)["off D"]])]
        if rated in (2005, 2015, 2026):
            import start
            poly = start.read()
            missing = sp.missing_columns(poly, rated, start.SET)
            assert set(poly_order()[missing]) == set(out[out < BASE]), f"{rated}: left out differs from the package's"
            theirs = poly[rated].error(start.solve(start.training(poly, rated), missing, np.full(2 * P, PAIR_STRENGTH)))
            assert abs(theirs - errors["today"]) < 1e-6, f"{rated}: today {errors['today']} against start.py {theirs}"
            print(f"{rated}: today's line equals start.py's, {theirs:.6f}; left out as the package leaves out", flush=True)
        np.savez(path, names=np.array(list(errors)), errors=np.array(list(errors.values())),
                 weights=np.array(list(weights.values())))
        print(f"{rated}: today {errors['today']:.3f}, " + ", ".join(f"{k} {v - errors['today']:+.3f}"
                                                                     for k, v in errors.items() if k != "today")
              + f" ({time.time() - started:.0f} s)", flush=True)


def reading(change: np.ndarray) -> dict:
    seasons, out = np.array(SEASONS), {}
    for era, first, last in ERAS:
        part = change[(seasons >= first) & (seasons <= last)]
        out[era] = part.mean()
        out[f"z {era[:4]}"] = part.mean() / (part.std(ddof=1) / np.sqrt(len(part)))
    out["all 30"] = change.mean()
    out["standard error"] = change.std(ddof=1) / np.sqrt(len(change))
    out["z"] = out["all 30"] / out["standard error"]
    out["seasons better"] = int((change < 0).sum())
    return out


def read() -> None:
    rows = [np.load(OUT / f"errors_{s}.npz") for s in SEASONS]
    names = list(rows[0]["names"])
    errors = np.stack([r["errors"] for r in rows])
    today = errors[:, names.index("today")]
    table = pd.DataFrame([dict(arm=n, **reading(errors[:, k] - today)) for k, n in enumerate(names) if n != "today"])
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda x: f"{x:+.3f}")
    print(f"today's line with its pairs, mean error {today.mean():.4f}\n")
    print(table.to_string(index=False))
    table.to_csv("outputs/csv/offcourt154.csv", index=False)
    print("\nthe rule:")
    for name in ("alone, defense", "with pairs, defense", "with pairs, both ends"):
        r = table[table.arm == name].iloc[0]
        c = table[table.arm == f"{name} shuffled"].iloc[0]
        good = all(r[era] < 0 for era, _, _ in ERAS) and r["all 30"] <= -0.02 and r["z"] <= -3 and abs(c["z"]) < 2
        print(f"  {name}: {'PASSES' if good else 'fails'}; shuffled z {c['z']:+.2f}")
    weights = np.stack([r["weights"] for r in rows])          # seasons x arms x [O, D, O shuffled, D shuffled]
    k = names.index("alone, defense")
    print(f"\nalone, defense: the weight on off-court plus-minus per standard deviation, raw sign, median over seasons "
          f"{np.median(weights[:, k, 1]):+.4f}")
    shares = pd.concat([pd.read_csv(OUT / f"r2_{s}.csv") for s in SEASONS])
    shares["era"] = pd.cut(shares.season, [1996, 2006, 2016, 2026], labels=[e for e, _, _ in ERAS])
    print("\nshare of off-court plus-minus a straight line on the end's 60 inputs carries, mean over sets:")
    print(shares.pivot_table(index="era", columns="side", values="r2", aggfunc="mean", observed=True).to_string())
    print(f"players without a value: {shares.missing.sum()} of {shares.players.sum()}")


if __name__ == "__main__":
    {"build": build, "score": score, "read": read}[sys.argv[1]]()
