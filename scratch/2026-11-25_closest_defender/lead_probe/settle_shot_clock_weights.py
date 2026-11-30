"""The shot-clock check again with a weight of its own for each look, from settle_shot_clock.py's saved units.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/lead_probe/settle_shot_clock_weights.py

In the first pass one weight multiplied the whole look, so a look made of a steady part (where he shoots from) and a
less steady part (the clock) could score worse than the steady part alone.  Here each added look is the step it adds
to the expected make, with its own weight:
    rate = league + sum of weight x (step per attempt, centered on the season) + (makes - full expected) / (attempts + k)
The weights and k are fitted on the other seasons and applied to the season left out.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
units = pd.read_parquet(HERE / "settle_shot_clock_units.parquet")
SEASONS = sorted(units.season.unique())
LOGGED = [2014, 2015]

# every estimate: the chain of expected makes, each one adding a look to the one before
CHAINS = {
    "location": ["e_location"],
    "location, then the play-by-play's shot clock": ["e_location", "e_clock"],
    "location, then dribble and touch": ["e_location", "e_looks"],
    "location, then dribble and touch, then the play-by-play's shot clock": ["e_location", "e_looks", "e_clock_looks"],
    "LOGGED: location, shot clock, dribble and touch": ["e_location", "e_clock", "e_clock_looks"],
    "LOGGED: the same, then the tracked shot clock": ["e_location", "e_clock", "e_clock_looks", "e_clock_looks_tracked"],
}


def steps(table: pd.DataFrame, chain: list) -> np.ndarray:
    """One column per look: the step it adds to the expected make per attempt, centered within the season."""
    columns, previous = [], None
    for name in chain:
        step = table[name] if previous is None else table[name] - table[previous]
        rate = step / table.attempts
        columns.append((rate - np.average(rate, weights=table.attempts)).to_numpy())
        previous = name
    return np.column_stack(columns)


def predict(table: pd.DataFrame, X: np.ndarray, chain: list, theta: np.ndarray) -> np.ndarray:
    weights, k = theta[:-1], np.exp(theta[-1])
    return 200 * (table.league.to_numpy() + X @ weights + (table.makes - table[chain[-1]]).to_numpy() / (table.attempts.to_numpy() + k))


def run(seasons: list, names: list, label: str) -> None:
    for n in (10, 20):
        part = units[(units.n == n) & units.season.isin(seasons)]
        blocks = {season: part[part.season == season] for season in seasons}
        results, fitted, weights = {name: [] for name in names}, {name: [] for name in names}, []
        for season in seasons:
            test = blocks[season]
            train = [blocks[other] for other in seasons if other != season]
            for name in names:
                chain = CHAINS[name]
                train_X = [steps(block, chain) for block in train]

                def loss(theta):
                    total, weight = 0.0, 0.0
                    for block, X in zip(train, train_X):
                        actual = 200 * block.later_makes.to_numpy() / block.later_attempts.to_numpy()
                        w = block.later_attempts.to_numpy()
                        total += (w * (predict(block, X, chain, theta) - actual) ** 2).sum()
                        weight += w.sum()
                    return total / weight
                start = np.array([1.0] * len(chain) + [np.log(60.0)])
                fit = minimize(loss, start, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-7})
                actual = 200 * test.later_makes.to_numpy() / test.later_attempts.to_numpy()
                w = test.later_attempts.to_numpy()
                results[name].append(float(np.average((predict(test, steps(test, chain), chain, fit.x) - actual) ** 2, weights=w)))
                fitted[name].append(fit.x[:-1])
            weights.append(test.later_attempts.sum())
        print(f"\n{label}, first {n} games, {len(part)} shooter-seasons")
        previous = None
        for name in names:
            errors = np.array(results[name])
            pooled = np.sqrt(np.average(errors, weights=weights))
            wins = "" if previous is None else f"  better than the row above in {int((errors < previous).sum())} of {len(seasons)} seasons"
            mean_weights = " ".join(f"{value:.2f}" for value in np.mean(fitted[name], axis=0))
            print(f"  {name:70s} {pooled:.3f}  weights {mean_weights}{wins}")
            previous = errors


run(SEASONS, ["location", "location, then the play-by-play's shot clock"], "eight seasons")
run(SEASONS, ["location, then dribble and touch", "location, then dribble and touch, then the play-by-play's shot clock"],
    "eight seasons")
run(LOGGED, ["LOGGED: location, shot clock, dribble and touch", "LOGGED: the same, then the tracked shot clock"],
    "the two logged seasons")
