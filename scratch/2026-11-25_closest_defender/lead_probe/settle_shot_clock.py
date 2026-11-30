"""Does the shot clock make a shooter's two-point percentage settle sooner? (the owner, 2026-11-30: "maybe add in
shot clock too?")

    OMP_NUM_THREADS=3 .venv/Scripts/python scratch/2026-11-25_closest_defender/lead_probe/settle_shot_clock.py

Two shot clocks:
    the play-by-play's own   how the possession reached the shot (putback, second chance, transition, early, and 7-14,
                             14-20 and 20+ seconds into the possession): the pipeline's `context`, known for every
                             season since 1997 with no request
    the tracked one          the shot log's SHOT_CLOCK, cut at the ranges the NBA's site serves (24-22, 22-18, 18-15,
                             15-7, 7-4, 4-0, and none), known per shot only in 2013-14 and 2014-15.  This is the most
                             the site's per-game shot-clock counts could give; pulling them would cost 7 requests a date

The test is settle_check.py's: for every shooter, his first n games with a two (n = 10, 20) and his games after them
(at least 20 games and 100 twos left); each estimate is the league's rate, the weighted look, and makes less the look
padded by its own constant; a two's expected make comes from a model fitted on the season's other games that knows no
shooter; every constant is fitted on the other seasons and applied to the season left out.  Errors are root mean
squared in points per 100 two-point attempts, weighted by the later attempts.

Part 1, the eight seasons with dribble and touch chances: location; + the play-by-play's shot clock; + dribble and
touch; + both.  Part 2, the two logged seasons: the same four, then + the tracked shot clock on top of both.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from openrapm.data.config import load_config
from openrapm.data.creation_counts import season_shots

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent.parent
SEASONS = [2014, 2015, 2016, 2017, 2019, 2024, 2025, 2026]
LOGGED = [2014, 2015]
DRIBBLE = ["q0", "q1", "q2", "q3", "q4"]
TOUCH = ["q0", "q1", "q2"]
CLOCK_EDGES = [4, 7, 15, 18, 22]          # the site's ranges: 4-0, 7-4, 15-7, 18-15, 22-18, 24-22; missing is its own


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
    shots = pd.read_parquet(path, columns=["game_id", "action_number", "date", "shooter", "value", "made", "spot",
                                           "has_counts"])
    dribble = pd.read_parquet(cache / f"{season}_{days}_f{days[:-1]}_dribble_Q.parquet")[DRIBBLE]
    touch = pd.read_parquet(cache / f"{season}_{days}_f{days[:-1]}_touch_Q.parquet")[TOUCH]
    dribble.columns = [f"dribble_{c}" for c in DRIBBLE]
    touch.columns = [f"touch_{c}" for c in TOUCH]
    looks = [*dribble.columns, *touch.columns]
    shots = pd.concat([shots.reset_index(drop=True), dribble.reset_index(drop=True), touch.reset_index(drop=True)],
                      axis=1)
    context = season_shots(season, load_config())[0][["game_id", "action_number", "context"]]
    shots = shots.merge(context, on=["game_id", "action_number"], how="left")
    if season in LOGGED:
        log = pd.read_parquet(BASE / "shared" / f"shotlog_{season}_full_joined.parquet",
                              columns=["game_id", "action_number", "shot_clock"])
        shots = shots.merge(log, on=["game_id", "action_number"], how="left")
        shots["tracked_clock"] = np.where(shots.shot_clock.isna(), -1, np.digitize(shots.shot_clock, CLOCK_EDGES))
    shots = shots[(shots.value == 2) & shots.has_counts.astype(bool)].reset_index(drop=True)
    made, games = shots.made.to_numpy(), shots.game_id.to_numpy()
    location = pd.DataFrame({"spot": shots.spot.astype("category").cat.codes})
    clock = pd.DataFrame({"context": shots.context.astype("category").cat.codes})
    sets = {
        "e_location": location,
        "e_clock": pd.concat([location, clock], axis=1),
        "e_looks": pd.concat([location, shots[looks]], axis=1),
        "e_clock_looks": pd.concat([location, clock, shots[looks]], axis=1),
    }
    if season in LOGGED:
        tracked = pd.DataFrame({"tracked_clock": shots.tracked_clock.to_numpy()})
        sets["e_clock_looks_tracked"] = pd.concat([location, clock, shots[looks], tracked], axis=1)
    for name, features in sets.items():
        shots[name] = expected(features, made, games)
    names = list(sets)
    per_game = shots.groupby(["shooter", "date", "game_id"], as_index=False).agg(
        attempts=("made", "size"), makes=("made", "sum"), **{name: (name, "sum") for name in names}
    ).sort_values(["shooter", "date", "game_id"])
    per_game["game_number"] = per_game.groupby("shooter").cumcount() + 1
    rows = []
    for n in (10, 20):
        first = per_game[per_game.game_number <= n].groupby("shooter")[["attempts", "makes", *names]].sum()
        later = per_game[per_game.game_number > n].groupby("shooter").agg(
            later_attempts=("attempts", "sum"), later_makes=("makes", "sum"), later_games=("game_id", "size"))
        both = first.join(later, how="inner")
        both = both[(both.later_games >= 20) & (both.later_attempts >= 100)].reset_index()
        both["n"], both["season"], both["league"] = n, season, made.mean()
        rows.append(both)
    print(f"{season}: {len(shots)} twos", flush=True)
    return pd.concat(rows, ignore_index=True)


def estimate(table: pd.DataFrame, kind: str, theta: np.ndarray) -> np.ndarray:
    if kind == "raw":
        k = np.exp(theta[0])
        return 200 * (table.makes + k * table.league) / (table.attempts + k)
    b, k2 = theta[0], np.exp(theta[1])
    look = table[kind] / table.attempts
    return 200 * (table.league + b * (look - table[f"{kind}_mean"]) + (table.makes - table[kind]) / (table.attempts + k2))


def error(table: pd.DataFrame, kind: str, theta: np.ndarray) -> float:
    actual = 200 * table.later_makes / table.later_attempts
    return float(np.average((estimate(table, kind, theta) - actual) ** 2, weights=table.later_attempts))


def score(units: pd.DataFrame, seasons: list, kinds: dict, label: str) -> None:
    for kind in kinds.values():
        if kind != "raw":
            units[f"{kind}_mean"] = units.groupby(["season", "n"])[kind].transform("sum") / \
                units.groupby(["season", "n"]).attempts.transform("sum")
    for n in (10, 20):
        part = units[(units.n == n) & units.season.isin(seasons)]
        results, weights = {name: [] for name in kinds}, []
        for season in seasons:
            train, test = part[part.season != season], part[part.season == season]
            for name, kind in kinds.items():
                start = np.array([np.log(60.0)]) if kind == "raw" else np.array([1.0, np.log(60.0)])
                fit = minimize(lambda theta: error(train, kind, theta), start, method="Nelder-Mead")
                results[name].append(error(test, kind, fit.x))
            weights.append(test.later_attempts.sum())
        noise = np.average(200 ** 2 * part.league * (1 - part.league) / part.later_attempts, weights=part.later_attempts)
        print(f"\n{label}, first {n} games: {len(part)} shooter-seasons; coin-flip noise {np.sqrt(noise):.2f}")
        previous = None
        for name in kinds:
            season_errors = np.array(results[name])
            pooled = np.sqrt(np.average(season_errors, weights=weights))
            wins = "" if previous is None else f"   seasons better than the row above: {int((season_errors < previous).sum())} of {len(seasons)}"
            print(f"  {name:58s} {pooled:.2f}{wins}")
            previous = season_errors


def main() -> None:
    units = pd.concat([season_units(season) for season in SEASONS], ignore_index=True)
    units.to_parquet(Path(__file__).resolve().parent / "settle_shot_clock_units.parquet", index=False)
    score(units, SEASONS, {"raw makes, padded": "raw", "location": "e_location",
                           "location + the play-by-play's shot clock": "e_clock",
                           "location + shot clock + dribble and touch": "e_clock_looks"}, "eight seasons")
    score(units, SEASONS, {"location + dribble and touch": "e_looks",
                           "location + dribble and touch + the play-by-play's shot clock": "e_clock_looks"},
          "eight seasons, the other order")
    score(units, LOGGED, {"location + shot clock + dribble and touch": "e_clock_looks",
                          "the same + the tracked shot clock, true per shot": "e_clock_looks_tracked"},
          "the two logged seasons")


if __name__ == "__main__":
    main()
