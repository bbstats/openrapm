"""Read-only: each fold's shot-look candidates, per player, from the fold's own fit games (the owner, 2026-11-30, through
the question tool: test "how he gets his twos" as a new input on the within-season test, no full build).

For every two-point attempt of a season (openrapm.data.creation_counts.season_shots, both phases), three expected makes,
each fitted on other games of the season with no shooter known:
    e_loc     the make rate of the shot's spot (rim, paint, mid, long two)
    e_clock   the make rate of the shot's spot and the play-by-play's shot clock (`context`: putback, second chance,
              transition, early, 7-14, 14-20, 20+ seconds), padded 20 shots toward e_loc
    e_full    2013-14 on, regular-season shots with dribble and touch chances only: a LightGBM on spot, context, the five
              dribble-range chances and the three touch-range chances (the lead's settings); e_clock elsewhere

What a fold may know.  A shot in a fold's fit games gets its expected makes from models trained on games that are in
neither the shot's own group nor the fold's held-back games.  Random folds: the groups are the season's four quarters of
a repeat, so a shot of quarter q in fold f reads a model trained on the other two quarters; one model serves the pair
(q, f) both ways.  Date folds: the fit games are split at random into three groups.  Held-back games reach nothing.

Per player, over his fit-game twos (sum of the per-shot amount, then padded toward the league, which is 0):
    a_loc        where he shoots from: e_loc less the league's rate, per attempt
    a_clock      the step the shot clock adds: e_clock less e_loc, per attempt
    a_surprise   his makes less e_clock, per attempt
    b_dt         the step the dribble and touch chances add: e_full less e_clock, per attempt with chances
    b_surprise   his makes less e_full, per attempt with chances
    c_*          the same five as points per 100 offensive possessions: 2 x 100 x sum / (possessions + k)
    a_raw, c_raw the control, no look at all: his makes less the league's rate, per attempt and per 100, padded the
                 same way; a surprise that gains no more than this gains through its padding, not its looks

Padding: padded = sum / (n + k), n his attempts (a_, b_) or offensive possessions in the fit games (c_), k the
season-fold's split-half pad k of box_rates.py (odd and even games of each player; sigma^2 within over tau^2 between,
players with 20 or more attempts or possessions in each half), the panel's own method; written to pads_<season>.parquet.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/looks.py --folds rebuilt_base --seasons 2016
"""
import argparse
import os
import sys
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import lightgbm as lgb
import numpy as np
import pandas as pd

from openrapm.box_rates import _odd_even_totals, _season_k
from openrapm.commands.build import season_lineup_rows
from openrapm.data.config import load_config, resolve
from openrapm.data.creation_counts import season_shots
from openrapm.swap_test import OFF

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent.parent
SPOTS = ["rim", "paint", "mid", "long_two"]
CONTEXTS = ["putback", "second_chance", "transition", "early", "s7_14", "s14_20", "s20_plus"]
DRIBBLE = [f"dribble_q{i}" for i in range(5)]
TOUCH = [f"touch_q{i}" for i in range(3)]
CLOCK_PAD = 20.0
MIN_HALF = 20.0
LOOKS = ["loc", "clock", "surprise", "dt", "surprise_full", "raw"]     # per-shot amounts, in this order
COLUMNS = {"a_loc": ("loc", "att"), "a_clock": ("clock", "att"), "a_surprise": ("surprise", "att"),
           "b_dt": ("dt", "att_counted"), "b_surprise": ("surprise_full", "att_counted"),
           "c_loc": ("loc", "poss"), "c_clock": ("clock", "poss"), "c_surprise": ("surprise", "poss"),
           "cb_dt": ("dt", "poss"), "cb_surprise": ("surprise_full", "poss"),
           "a_raw": ("raw", "att"), "c_raw": ("raw", "poss")}     # the control: raw makes less the league, no look
TIERS = [(1, 30), (31, 90), (91, 150), (151, 300), (301, 100000)]
TIER_NAMES = ["top30", "31_90", "91_150", "151_300", "301_up"]


def tracking_shots(season: int) -> pd.DataFrame | None:
    """game_id, action_number, the eight chances, for the regular-season shots placed from per-game counts; None when the
    season's files are not on disk."""
    out_dir, cache = BASE / "season" / "out", BASE / "season" / "cache"
    found = [p for p in out_dir.glob(f"{season}_*d_per_shot.parquet") if p.name != "2026_93d_per_shot.parquet"]
    if not found:
        return None
    path = found[0]
    days = path.name.split("_")[1]
    dribble_path = cache / f"{season}_{days}_f{days[:-1]}_dribble_Q.parquet"
    touch_path = cache / f"{season}_{days}_f{days[:-1]}_touch_Q.parquet"
    if not (dribble_path.exists() and touch_path.exists()):
        return None
    shots = pd.read_parquet(path, columns=["game_id", "action_number", "has_counts"])
    dribble = pd.read_parquet(dribble_path)[[f"q{i}" for i in range(5)]]
    touch = pd.read_parquet(touch_path)[[f"q{i}" for i in range(3)]]
    assert len(dribble) == len(shots) == len(touch), (season, len(shots), len(dribble), len(touch))
    dribble.columns, touch.columns = DRIBBLE, TOUCH
    out = pd.concat([shots.reset_index(drop=True), dribble.reset_index(drop=True), touch.reset_index(drop=True)], axis=1)
    return out[out.has_counts.astype(bool)].drop(columns="has_counts")


def twos(season: int, cfg: dict) -> tuple[pd.DataFrame, bool]:
    shots = season_shots(season, cfg)[0]
    shots = shots[shots.value == 2][["game_id", "action_number", "shooter", "made", "spot", "context"]].copy()
    shots["game_id"] = shots.game_id.astype(str)
    shots["spot_code"] = pd.Categorical(shots.spot, categories=SPOTS).codes
    shots["context_code"] = pd.Categorical(shots.context, categories=CONTEXTS).codes
    tracking = tracking_shots(season)
    if tracking is None:
        shots["counted"] = False
        for name in [*DRIBBLE, *TOUCH]:
            shots[name] = np.nan
        return shots.reset_index(drop=True), False
    tracking["game_id"] = tracking.game_id.astype(str)
    shots = shots.merge(tracking, on=["game_id", "action_number"], how="left")
    shots["counted"] = shots[DRIBBLE[0]].notna()
    return shots.reset_index(drop=True), True


def expectations(shots: pd.DataFrame, train: np.ndarray, score: np.ndarray, with_tracking: bool) -> dict:
    """{e_loc, e_clock, e_full, league} for the rows `score`, every model fitted on the rows `train`."""
    fit = shots[train]
    league = float(fit.made.mean())
    by_spot = fit.groupby("spot_code").made.agg(["sum", "size"])
    loc_rate = (by_spot["sum"] / by_spot["size"]).reindex(range(-1, len(SPOTS))).fillna(league)
    cell = fit.groupby(["spot_code", "context_code"]).made.agg(["sum", "size"])
    target = shots[score]
    e_loc = loc_rate.reindex(target.spot_code).to_numpy()
    key = pd.MultiIndex.from_arrays([target.spot_code, target.context_code])
    sums = cell["sum"].reindex(key).fillna(0.0).to_numpy()
    sizes = cell["size"].reindex(key).fillna(0.0).to_numpy()
    e_clock = (sums + CLOCK_PAD * e_loc) / (sizes + CLOCK_PAD)
    e_full = e_clock.copy()
    if with_tracking:
        features = ["spot_code", "context_code", *DRIBBLE, *TOUCH]
        fit_counted = fit[fit.counted]
        target_counted = target.counted.to_numpy()
        if len(fit_counted) > 1000 and target_counted.any():
            model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=300,
                                       n_jobs=1, verbose=-1)
            model.fit(fit_counted[features], fit_counted.made.to_numpy())
            e_full[target_counted] = model.predict_proba(target[target_counted][features])[:, 1]
    return dict(e_loc=e_loc, e_clock=e_clock, e_full=e_full, league=np.full(len(target), league))


def fold_groups(folds: pd.DataFrame, split: str, season: int) -> list:
    """[(repeat, fold, game_id -> group, the held-back group)]: random folds use the repeat's four quarters, date folds
    three random groups of the fit games and the label "held"."""
    out = []
    if split == "date":
        column = folds["r0"]
        fit_games = column.index[column.to_numpy() == -1]
        rng = np.random.default_rng(season)
        group = pd.Series("held", index=column.index, dtype=object)
        group[fit_games] = [str(g) for g in rng.integers(0, 3, len(fit_games))]
        out.append((0, 0, group, "held"))
        return out
    for repeat_name in folds.columns:
        repeat = int(repeat_name[1:])
        column = folds[repeat_name].astype(str)
        for fold in sorted(folds[repeat_name].unique()):
            out.append((repeat, int(fold), column, str(fold)))
    return out


def pad_k(player_game: pd.DataFrame, amount: str, n: str) -> float:
    """The split-half pad k of the rate sum(amount) / sum(n), in units of n (box_rates._season_k)."""
    keep = player_game[player_game[n] > 0]
    players, player = np.unique(keep.player_id.to_numpy(), return_inverse=True)
    games = np.unique(keep.game_id.to_numpy(), return_inverse=True)[1]
    counts_a, n_a, counts_b, n_b = _odd_even_totals(player, games, keep[[amount]].to_numpy(float),
                                                    keep[n].to_numpy(float), len(players))
    both = (n_a >= MIN_HALF) & (n_b >= MIN_HALF)
    if both.sum() < 20:
        return float("nan")
    return float(_season_k(counts_a[both], n_a[both], counts_b[both], n_b[both])[0])


def season_candidates(season: int, cfg: dict, tag: str, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    shots, with_tracking = twos(season, cfg)
    folds_path = resolve(cfg, "within") / tag / f"folds_{season}.parquet"
    folds = pd.read_parquet(folds_path)
    folds.index = folds.index.astype(str)
    stints = season_lineup_rows(cfg, season)
    stints = stints.assign(game_id=stints.game_id.astype(str))
    long = pd.DataFrame({"player_id": stints[OFF].to_numpy(dtype=np.int64).ravel(),
                         "game_id": np.repeat(stints.game_id.to_numpy(), 5),
                         "poss": np.repeat(stints.poss.to_numpy(float), 5)})
    player_poss = long.groupby(["player_id", "game_id"], as_index=False).poss.sum()
    cache: dict = {}
    rows, pads = [], []
    for repeat, fold, group_of_game, held in fold_groups(folds, split, season):
        group = group_of_game.reindex(shots.game_id).to_numpy()
        missing = pd.isna(group)
        assert not missing.any(), (season, int(missing.sum()), "shots in games the fold file lacks")
        fit_rows = group != held
        amounts = {name: np.full(len(shots), np.nan) for name in ("e_loc", "e_clock", "e_full", "league")}
        for q in sorted(set(group[fit_rows])):
            key = (repeat, frozenset({q, held})) if split != "date" else (season, q)
            score_rows = group == q
            if key not in cache or split == "date":
                train = ~np.isin(group, [q, held])
                both = score_rows | (group == held) if split != "date" else score_rows
                cache[key] = (both, expectations(shots, train, both, with_tracking))
            both, found = cache[key]
            at = np.flatnonzero(both)
            pick = score_rows[at]
            for name in amounts:
                amounts[name][at[pick]] = found[name][pick]
        fit = shots[fit_rows].copy()
        for name in amounts:
            fit[name] = amounts[name][fit_rows]
        assert fit[["e_loc", "e_clock", "e_full"]].notna().all().all()
        fit["loc"] = fit.e_loc - fit.league
        fit["clock"] = fit.e_clock - fit.e_loc
        fit["surprise"] = fit.made - fit.e_clock
        fit["raw"] = fit.made - fit.league
        counted = fit.counted.to_numpy()
        fit["dt"] = np.where(counted, fit.e_full - fit.e_clock, 0.0)
        fit["surprise_full"] = np.where(counted, fit.made - fit.e_full, 0.0)
        fit["att"] = 1.0
        fit["att_counted"] = counted.astype(float)
        per_game = (fit.rename(columns={"shooter": "player_id"})
                    .groupby(["player_id", "game_id"], as_index=False)[[*LOOKS, "att", "att_counted"]].sum())
        fit_games = set(group_of_game.index[group_of_game.to_numpy() != held])
        poss = player_poss[player_poss.game_id.isin(fit_games)]
        per_game = poss.merge(per_game, on=["player_id", "game_id"], how="outer").fillna(0.0)
        for name in LOOKS:
            per_game[f"{name}_pts"] = 2.0 * per_game[name]
        totals = per_game.groupby("player_id")[[*LOOKS, *[f"{n}_pts" for n in LOOKS], "att", "att_counted", "poss"]].sum()
        out = pd.DataFrame(index=totals.index)
        ks = {}
        for column, (amount, n) in COLUMNS.items():
            source = f"{amount}_pts" if n == "poss" else amount
            if column.startswith(("b", "cb")) and not with_tracking:
                out[column] = 0.0
                ks[column] = float("nan")
                continue
            k = pad_k(per_game, source, n)
            ks[column] = k
            k_used = k if np.isfinite(k) else 0.0
            scale = 100.0 if n == "poss" else 1.0
            out[column] = scale * totals[source] / (totals[n] + k_used).where(totals[n] + k_used > 0, 1.0)
        out["att"], out["att_counted"], out["poss"] = totals.att, totals.att_counted, totals.poss
        rank = out.poss.rank(ascending=False, method="first")
        out["tier"] = 0
        for number, (low, high) in enumerate(TIERS):
            out.loc[(rank >= low) & (rank <= high), "tier"] = number
        rows.append(out.reset_index().assign(season=season, repeat=repeat, fold=fold))
        pads.append(dict(season=season, repeat=repeat, fold=fold, **ks))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(pads)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", default="rebuilt_base", help="fold-set stem: <stem>_early,<stem>_within, or a date tag")
    parser.add_argument("--split", default="random", choices=("random", "date"))
    parser.add_argument("--seasons", default="1997-2026")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    if "-" in args.seasons:
        first, last = (int(x) for x in args.seasons.split("-"))
        seasons = list(range(first, last + 1))
    else:
        seasons = [int(x) for x in args.seasons.split(",")]
    out = resolve(cfg, "outputs") / "direct" / "looks" / "cands" / args.folds
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for season in seasons:
        path = out / f"cands_{season}.parquet"
        has_tracking = tracking_shots(season) is not None
        if path.exists() and not args.force:
            done = pd.read_parquet(path, columns=["b_dt"])
            if not has_tracking or done.b_dt.abs().sum() > 0:
                continue
        if args.split == "date":
            tag = args.folds
        else:
            tag = f"{args.folds}_early" if season <= 2016 else f"{args.folds}_within"
        table, pads = season_candidates(season, cfg, tag, args.split)
        table.to_parquet(path, index=False)
        pads.to_parquet(out / f"pads_{season}.parquet", index=False)
        mean_k = pads.drop(columns=["season", "repeat", "fold"]).mean()
        print(f"{season}: {len(table)} rows, tracking {has_tracking}; mean pad k "
              + ", ".join(f"{c} {v:.0f}" for c, v in mean_k.items() if np.isfinite(v))
              + f" ({time.time() - started:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
