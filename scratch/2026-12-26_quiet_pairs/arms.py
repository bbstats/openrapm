"""Experiment 153's first read (notes/DECISIONS.md, "Experiment 153"): how hard each pair of Box Adj's inputs is held back.
Reads outputs/second_prior/poly152_line alone; writes each rated season's errors to outputs/direct/quiet153/ as it comes and
skips a season already written.

    .venv/Scripts/python scratch/2026-12-26_quiet_pairs/arms.py                            # the reference and the three arms
    .venv/Scripts/python scratch/2026-12-26_quiet_pairs/arms.py --control kind --draw 0    # a control draw: kind or input
    .venv/Scripts/python scratch/2026-12-26_quiet_pairs/arms.py --read                     # the tables and the rule
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

import start
from start import FIRST, HEAVY, P, PENALTY, SECOND, SEASONS, SET, SURROUNDINGS
from openrapm import rating_line, second_prior as sp

OUT = Path("outputs/direct/quiet153")
REFERENCE = (1.0, 1.8, 3.2, 5.6, 10.0, 18.0)       # one strength for all, experiment 152's scale read
VALUES = (1.8, 3.2, 5.6, 10.0)
POWERS, LEVELS = (0.5, 1.0, 2.0), (1.8, 3.2, 5.6)
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
ARMS = ("reference", "by end", "by kind", "by input")
N_INPUTS = len(SURROUNDINGS)


def kinds(surroundings: np.ndarray) -> np.ndarray:
    """0 own x own, 1 own x surroundings, 2 surroundings x surroundings, for each of an end's P pairs."""
    return surroundings[FIRST].astype(int) + surroundings[SECOND].astype(int)


def settings() -> list:
    """(arm, label, how) for every setting; `how` makes the 2 x P strengths from a season's v."""
    out = [("reference", f"{s}", ("all", s)) for s in REFERENCE]
    out += [("by end", f"O {a} D {b}", ("end", a, b)) for a, b in itertools.product(VALUES, VALUES)]
    out += [("by kind", f"own {a} mixed {b} surr {c}", ("kind", a, b, c)) for a, b, c in itertools.product(VALUES, VALUES, VALUES)]
    out += [("by input", f"g {g} level {lv}", ("input", g, lv)) for g, lv in itertools.product(POWERS, LEVELS)]
    return out


class Prepared:
    """One rated season's training sums, scaled once; every setting changes only the ridge on the pairs."""

    def __init__(self, total: rating_line.RatingSums, left_out) -> None:
        size = total.Q.shape[0]
        at = np.setdiff1d(np.arange(size), np.asarray(left_out, dtype=int))
        square = np.diag(total.Q)[at] / total.sw
        keep = square > rating_line.NO_SPREAD
        self.at, square = at[keep], square[keep]
        self.scale = 1.0 / np.sqrt(square)
        self.gram = np.asarray(total.Q[np.ix_(self.at, self.at)]) * np.outer(self.scale, self.scale) / total.sw
        self.rhs = total.c[self.at] * self.scale / total.sw
        where = np.full(size, -1)
        where[HEAVY.columns] = np.arange(2 * P)
        self.pair = where[self.at]                       # a column's place among the 2 x P pairs, -1 for the rest
        self.count = int((self.pair >= 0).sum())         # pairs in the solve, before any is held harder
        self.size, self.floored = size, 0

    def solve(self, strength: np.ndarray) -> tuple:
        """(weights, the same on columns at one standard deviation, by pair, NaN for a pair left out)."""
        ridge = np.where(self.pair >= 0, strength[np.maximum(self.pair, 0)] * self.count / 1000.0, PENALTY)
        self.floored += int((ridge < PENALTY).sum())
        gram = self.gram.copy()
        gram[np.diag_indices_from(gram)] += np.maximum(ridge, PENALTY)
        standard = cho_solve(cho_factor(gram, overwrite_a=True, check_finite=False), self.rhs)
        weights = np.zeros(self.size)
        weights[self.at] = standard * self.scale
        by_pair = np.full(2 * P, np.nan)
        by_pair[self.pair[self.pair >= 0]] = standard[self.pair >= 0]
        return weights, by_pair


def input_share(by_pair: np.ndarray) -> np.ndarray:
    """v: 2 x 60, each input's mean squared pair weight over its end's mean; 1 where an input has no pair in the solve."""
    v = np.ones((2, N_INPUTS))
    for end in range(2):
        square = by_pair[end * P:(end + 1) * P] ** 2
        mean = np.array([np.nanmean(square[(FIRST == i) | (SECOND == i)]) if np.isfinite(square[(FIRST == i) | (SECOND == i)]).any()
                         else np.nan for i in range(N_INPUTS)])
        v[end] = np.where(np.isfinite(mean), mean / np.nanmean(mean), 1.0)
    return v


def strengths(how: tuple, v: np.ndarray, kind: np.ndarray, in_solve: np.ndarray) -> np.ndarray:
    if how[0] == "all":
        return np.full(2 * P, how[1])
    if how[0] == "end":
        return np.repeat([how[1], how[2]], P).astype(float)
    if how[0] == "kind":
        return np.tile(np.array(how[1:])[kind], 2).astype(float)
    g, level = how[1], how[2]
    out = np.zeros(2 * P)
    for end in range(2):
        raw = 3.2 / (v[end][FIRST] * v[end][SECOND]) ** g
        mine = in_solve[end * P:(end + 1) * P]
        out[end * P:(end + 1) * P] = raw * level / np.exp(np.log(raw[mine]).mean())
    return out


def run(control: str | None, draw: int) -> None:
    folder = OUT if control is None else OUT / f"control_{control}_{draw}"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(153 + draw)
    surroundings, shuffle = SURROUNDINGS, np.tile(np.arange(N_INPUTS), (2, 1))
    if control == "kind":
        surroundings = np.zeros(N_INPUTS, dtype=bool)
        surroundings[rng.choice(N_INPUTS, int(SURROUNDINGS.sum()), replace=False)] = True
    if control == "input":
        shuffle = np.array([rng.permutation(N_INPUTS) for _ in range(2)])
    kind = kinds(surroundings)
    every = settings()
    if control is not None:
        every = [s for s in every if s[0] == f"by {control}"]
    sums = start.read()
    checked = False
    for rated in SEASONS:
        path = folder / f"errors_{rated}.npz"
        if path.exists():
            continue
        began = time.time()
        total, out = start.training(sums, rated), sp.missing_columns(sums, rated, SET)
        test = sums[rated]
        Q = np.asarray(test.Q)

        def error(w: np.ndarray) -> float:
            return float((test.yy - 2.0 * w @ test.c + w @ Q @ w) / test.sw)

        prep = Prepared(total, out)
        first, by_pair = prep.solve(np.full(2 * P, 3.2))
        if not checked:
            gap = np.abs(first - start.solve(total, out, np.full(2 * P, 3.2))).max()
            assert gap < 1e-9, f"the prepared solve is not start.solve: {gap}"
            checked = True
        v = input_share(by_pair)[np.arange(2)[:, None], shuffle]
        in_solve = np.isfinite(by_pair)
        line = error(rating_line.every_weight([total], PENALTY, np.union1d(out, HEAVY.columns).astype(int)))
        errors = np.array([error(prep.solve(strengths(how, v, kind, in_solve))[0]) for _, _, how in every])
        np.savez(path, line=line, errors=errors, arms=np.array([a for a, _, _ in every]),
                 labels=np.array([lab for _, lab, _ in every]), v=v, floored=prep.floored)
        print(f"{rated}: {len(every)} settings in {time.time() - began:.0f} s; line {line:.3f}; "
              f"floored ridges {prep.floored}", flush=True)


def load(folder: Path) -> tuple:
    rows = [np.load(folder / f"errors_{s}.npz") for s in SEASONS]
    return (np.array([r["line"] for r in rows]), np.stack([r["errors"] for r in rows]),
            rows[0]["arms"], rows[0]["labels"])


def chosen(errors: np.ndarray) -> tuple:
    """Each rated season's error at the setting with the lowest mean error on the seasons more than one from it."""
    out, pick = np.zeros(len(SEASONS)), np.zeros(len(SEASONS), dtype=int)
    for row, rated in enumerate(SEASONS):
        far = [k for k, s in enumerate(SEASONS) if abs(s - rated) > 1]
        pick[row] = int(np.argmin(errors[far].mean(axis=0)))
        out[row] = errors[row, pick[row]]
    return out, pick


def reading(change: np.ndarray) -> dict:
    seasons, out = np.array(SEASONS), {}
    for era, first, last in ERAS:
        part = change[(seasons >= first) & (seasons <= last)]
        out[era] = part.mean()
        out[f"z {era[:4]}"] = part.mean() / (part.std(ddof=1) / np.sqrt(len(part)))
    out["all 30"] = change.mean()
    out["z"] = change.mean() / (change.std(ddof=1) / np.sqrt(len(change)))
    out["seasons better"] = int((change < 0).sum())
    return out


def passes(r: dict) -> bool:
    return all(r[era] < 0 for era, _, _ in ERAS) and r["all 30"] <= -0.02 and r["z"] <= -3


def read() -> None:
    line, errors, arms, labels = load(OUT)
    reference, _ = chosen(errors[:, arms == "reference"])
    rows, picks = [], {}
    for arm in ARMS:
        mine = arms == arm
        value, pick = chosen(errors[:, mine])
        picks[arm] = np.asarray(labels[mine])[pick]
        for at, label in enumerate(labels[mine]):
            rows.append(dict(arm=arm, setting=label, against="line", **reading(errors[:, mine][:, at] - line)))
        rows.append(dict(arm=arm, setting="chosen", against="line", **reading(value - line)))
        rows.append(dict(arm=arm, setting="chosen", against="reference", **reading(value - reference)))
    table = pd.DataFrame(rows)
    Path("outputs/csv").mkdir(exist_ok=True)
    table.to_csv("outputs/csv/quiet153.csv", index=False)
    pd.DataFrame(picks, index=pd.Index(SEASONS, name="season")).to_csv("outputs/csv/quiet153_picks.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda x: f"{x:+.3f}")
    chosen_rows = table[table.setting == "chosen"]
    print(f"the line's mean error {line.mean():.4f}\n")
    print(chosen_rows.to_string(index=False))
    for arm in ARMS[1:]:
        best = table[(table.arm == arm) & (table.against == "line") & (table.setting != "chosen")].nsmallest(5, "all 30")
        print(f"\n{arm}, the five best fixed settings against the line:\n{best.to_string(index=False)}")
    print("\nthe rule, against the reference, before any control:")
    for arm in ARMS[1:]:
        r = chosen_rows[(chosen_rows.arm == arm) & (chosen_rows.against == "reference")].iloc[0].to_dict()
        print(f"  {arm}: {'PASSES the rest of the rule' if passes(r) else 'fails'}")
    for control in ("kind", "input"):
        for draw in range(3):
            folder = OUT / f"control_{control}_{draw}"
            if all((folder / f"errors_{s}.npz").exists() for s in SEASONS):
                _, cerr, _, _ = load(folder)
                r = reading(chosen(cerr)[0] - reference)
                print(f"control by {control}, draw {draw}: {r['all 30']:+.3f}, z {r['z']:+.2f}, "
                      f"{'inside' if abs(r['z']) < 2 else 'OUTSIDE'} z +-2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", choices=("kind", "input"))
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument("--read", action="store_true")
    args = parser.parse_args()
    read() if args.read else run(args.control, args.draw)
