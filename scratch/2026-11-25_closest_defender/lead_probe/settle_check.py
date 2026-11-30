"""The lead's own check of the `stabilize` agent's headline: does a shooter's two-point percentage settle sooner
when it is rebuilt from how he gets his twos (dribbles and touch time)?

    OMP_NUM_THREADS=3 .venv/Scripts/python scratch/2026-11-25_closest_defender/lead_probe/settle_check.py

Written from scratch, sharing no code with the agent.  Eight regular seasons.  For every shooter, his first n games
with a two-point attempt (n = 10 and 20) and his games after them (at least 20 games and 100 twos left).  Three
estimates of his two-point rate over those later games, in points per 100 attempts:
    raw           (makes + k x the league's rate) / (attempts + k)
    location      the rate the league makes from his locations, weighted b, plus makes less that, padded by k2
    dribble/touch the same with each two's expected make from its location and its dribble and touch-time chances
A two's expected make comes from a model fitted on the season's other games and knows no shooter.  k, b and k2 are
fitted on the other seven seasons and applied to the season left out.  The error is weighted by the later attempts.
A fourth row gives every shooter the dribble and touch chances of another shooter's twos (shuffled within season and
location), which should lose what the real ones gain.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent.parent
SEASONS = [2014, 2015, 2016, 2017, 2019, 2024, 2025, 2026]
DRIBBLE = ["q0", "q1", "q2", "q3", "q4"]
TOUCH = ["q0", "q1", "q2"]
rng = np.random.default_rng(1130)


def expected(features: pd.DataFrame, made: np.ndarray, games: np.ndarray) -> np.ndarray:
    out = np.zeros(len(features))
    for fit_rows, score_rows in GroupKFold(n_splits=5).split(features, made, games):
        model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=300,
                                   n_jobs=3, verbose=-1)
        model.fit(features.iloc[fit_rows], made[fit_rows])
        out[score_rows] = model.predict_proba(features.iloc[score_rows])[:, 1]
    return out


def season_units(season: int) -> pd.DataFrame:
    out_dir, cache = BASE / "season" / "out", BASE / "season" / "cache"
    path = [p for p in out_dir.glob(f"{season}_*d_per_shot.parquet") if "93d" not in p.name][0]
    days = path.name.split("_")[1]
    shots = pd.read_parquet(path, columns=["game_id", "date", "shooter", "value", "made", "spot", "has_counts"])
    dribble = pd.read_parquet(cache / f"{season}_{days}_f{days[:-1]}_dribble_Q.parquet")[DRIBBLE]
    touch = pd.read_parquet(cache / f"{season}_{days}_f{days[:-1]}_touch_Q.parquet")[TOUCH]
    dribble.columns = [f"dribble_{c}" for c in DRIBBLE]
    touch.columns = [f"touch_{c}" for c in TOUCH]
    shots = pd.concat([shots.reset_index(drop=True), dribble.reset_index(drop=True), touch.reset_index(drop=True)],
                      axis=1)
    shots = shots[(shots.value == 2) & shots.has_counts.astype(bool)].reset_index(drop=True)
    looks = [*dribble.columns, *touch.columns]
    made, games = shots.made.to_numpy(), shots.game_id.to_numpy()
    location = pd.DataFrame({"spot": shots.spot.astype("category").cat.codes})
    shots["e_location"] = expected(location, made, games)
    shots["e_looks"] = expected(pd.concat([location, shots[looks]], axis=1), made, games)
    shuffled = shots[looks].to_numpy().copy()
    for _, rows in shots.groupby("spot").indices.items():
        shuffled[rows] = shuffled[rng.permutation(rows)]
    shots["e_other"] = expected(pd.concat([location, pd.DataFrame(shuffled, columns=looks)], axis=1), made, games)
    league = made.mean()
    per_game = shots.groupby(["shooter", "date", "game_id"], as_index=False).agg(
        attempts=("made", "size"), makes=("made", "sum"), e_location=("e_location", "sum"),
        e_looks=("e_looks", "sum"), e_other=("e_other", "sum")).sort_values(["shooter", "date", "game_id"])
    per_game["game_number"] = per_game.groupby("shooter").cumcount() + 1
    rows = []
    for n in (10, 20):
        first = per_game[per_game.game_number <= n].groupby("shooter")[
            ["attempts", "makes", "e_location", "e_looks", "e_other"]].sum()
        later = per_game[per_game.game_number > n].groupby("shooter").agg(
            later_attempts=("attempts", "sum"), later_makes=("makes", "sum"), later_games=("game_id", "size"))
        both = first.join(later, how="inner")
        both = both[(both.later_games >= 20) & (both.later_attempts >= 100)].reset_index()
        both["n"], both["season"], both["league"] = n, season, league
        rows.append(both)
    print(f"{season}: {len(shots)} twos, league {league:.4f}", flush=True)
    return pd.concat(rows, ignore_index=True)


def estimate(table: pd.DataFrame, kind: str, theta: np.ndarray) -> np.ndarray:
    """The estimated later rate, in points per 100 two-point attempts."""
    if kind == "raw":
        k = np.exp(theta[0])
        rate = (table.makes + k * table.league) / (table.attempts + k)
    else:
        b, k2 = theta[0], np.exp(theta[1])
        look = table[kind] / table.attempts
        rate = table.league + b * (look - table.look_mean) + (table.makes - table[kind]) / (table.attempts + k2)
    return 200 * rate


def error(table: pd.DataFrame, kind: str, theta: np.ndarray) -> float:
    actual = 200 * table.later_makes / table.later_attempts
    return float(np.average((estimate(table, kind, theta) - actual) ** 2, weights=table.later_attempts))


def main() -> None:
    units = pd.concat([season_units(season) for season in SEASONS], ignore_index=True)
    units.to_parquet(Path(__file__).resolve().parent / "settle_check_units.parquet", index=False)
    kinds = {"raw": "raw", "location": "e_location", "dribble and touch": "e_looks",
             "another shooter's dribble and touch": "e_other"}
    for n in (10, 20):
        part = units[units.n == n].copy()
        results = {name: [] for name in kinds}
        weights = []
        for season in SEASONS:
            train, test = part[part.season != season].copy(), part[part.season == season].copy()
            for name, kind in kinds.items():
                for frame in (train, test):
                    if kind != "raw":
                        frame["look_mean"] = frame.groupby("season")[kind].transform("sum") / \
                            frame.groupby("season").attempts.transform("sum")
                start = np.array([np.log(60.0)]) if kind == "raw" else np.array([1.0, np.log(60.0)])
                fit = minimize(lambda theta: error(train, kind, theta), start, method="Nelder-Mead")
                results[name].append(error(test, kind, fit.x))
            weights.append(test.later_attempts.sum())
        noise = np.average(200 ** 2 * part.league * (1 - part.league) / part.later_attempts, weights=part.later_attempts)
        print(f"\nfirst {n} games: {len(part)} shooter-seasons; coin-flip noise in the later rate {np.sqrt(noise):.2f}")
        base = np.array(results["location"])
        for name in kinds:
            season_errors = np.array(results[name])
            pooled = np.sqrt(np.average(season_errors, weights=weights))
            print(f"  {name:36s} error {pooled:.2f}   seasons better than location: "
                  f"{int((season_errors < base).sum())} of 8   by season: "
                  f"{' '.join(f'{np.sqrt(e):.2f}' for e in season_errors)}")


if __name__ == "__main__":
    main()
