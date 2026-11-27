"""Question 2: each field's puzzle solved from per-quarter counts built from the log itself, as the site serves them
(per shooter, per quarter, twos and threes apart, attempts in each range; every overtime together).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f3_solve.py <season> [field ...]

Prior: a play-by-play LightGBM of the field's range, fitted on the other four folds of games.  Solve: every shot of a
shooter-quarter placed so the counts come out right (pinning/common.py's exact placement).  Placebo (season 2015
only): each shooter's counts taken from his previous quarter.  Attempts only: no makes enter any count.

writes cache/prior_<season>_<field>.npy, cache/solved_<season>_<field>.npy, cache/placebo_<season>_<field>.npy,
       f3_solve_<season>.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fcommon import FIELDS, forced_share, load, moved_counts, oof_prior, own_counts, solve  # noqa: E402

CACHE = HERE / "cache"


def get_prior(s, season, field):
    path = CACHE / f"prior_{season}_{field}.npy"
    if path.exists():
        return np.load(path)
    P = oof_prior(s, f"c_{field}", len(FIELDS[field]))
    np.save(path, P)
    return P


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    season = int(sys.argv[1])
    fields = sys.argv[2:] or list(FIELDS)
    s = load(season)
    rows = []
    for field in fields:
        K = len(FIELDS[field])
        cls = s[f"c_{field}"].to_numpy()
        t0 = time.time()
        P = get_prior(s, season, field)
        t1 = time.time()
        path = CACHE / f"solved_{season}_{field}.npy"
        if path.exists():
            Q = np.load(path)
        else:
            Q = solve(s, P, own_counts(cls, K))
            np.save(path, Q)
        t2 = time.time()
        r = dict(season=season, field=field, shots=len(s),
                 share_of_shots_in_each_range=" / ".join(f"{x:.3f}" for x in np.bincount(cls, minlength=K) / len(s)),
                 forced_outright=forced_share(s, cls, K).mean(),
                 top1_largest_range=np.bincount(cls).max() / len(s),
                 top1_prior=(P.argmax(1) == cls).mean(), top1_solved=(Q.argmax(1) == cls).mean(),
                 chance_of_truth_prior=P[np.arange(len(s)), cls].mean(),
                 chance_of_truth_solved=Q[np.arange(len(s)), cls].mean())
        if season == 2015:
            path = CACHE / f"placebo_{season}_{field}.npy"
            if path.exists():
                Pl = np.load(path)
            else:
                Pl = solve(s, P, moved_counts(s, cls, K))
                np.save(path, Pl)
            r["top1_placebo_moved_quarter"] = (Pl.argmax(1) == cls).mean()
            r["chance_of_truth_placebo"] = Pl[np.arange(len(s)), cls].mean()
        for v in (2, 3):
            m = (s.value == v).to_numpy()
            r[f"top1_prior_{v}s"] = (P[m].argmax(1) == cls[m]).mean()
            r[f"top1_solved_{v}s"] = (Q[m].argmax(1) == cls[m]).mean()
        r["seconds_prior"], r["seconds_solve"] = t1 - t0, t2 - t1
        rows.append(r)
        print(pd.DataFrame([r]).round(4).T.to_string(), flush=True)
    out = pd.DataFrame(rows)
    path = HERE / f"f3_solve_{season}.csv"
    if path.exists():
        old = pd.read_csv(path)
        out = pd.concat([old[~old.field.isin(out.field)], out], ignore_index=True)
    out.to_csv(path, index=False)


if __name__ == "__main__":
    main()
