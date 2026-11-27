"""Checks: the restricted exact placement equals the pinning agent's and brute force; its likelihood equals the brute
sum; the counts of one date parse and match the play-by-play's attempts.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/test_base.py
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "pinning"))
from base import Groups, date_counts, exact_marginals, shots  # noqa: E402
from common import exact_marginals as pin_exact  # noqa: E402

rng = np.random.default_rng(0)
for trial in range(30):
    n = int(rng.integers(1, 7))
    P = rng.dirichlet(np.ones(5), size=n)
    counts = np.bincount(rng.integers(0, 5, n), minlength=5)
    brute = np.zeros((n, 5))
    tot = 0.0
    for combo in itertools.product(range(5), repeat=n):
        if not np.array_equal(np.bincount(combo, minlength=5), counts):
            continue
        w = np.prod([P[i, b] for i, b in enumerate(combo)])
        tot += w
        for i, b in enumerate(combo):
            brute[i, b] += w
    brute /= brute.sum(1, keepdims=True)
    got, ll = exact_marginals(P, counts)
    assert np.allclose(got, brute, atol=1e-9), (trial, got, brute)
    assert np.isclose(ll, np.log(tot)), (ll, np.log(tot))
    assert np.allclose(got, pin_exact(P, counts), atol=1e-9)
print("exact placement and likelihood: ok")

s = shots(2015)
print(f"2015 shots {len(s)}, logged {s.in_log.sum()}, dates {s.date.nunique()}, spot missing {(s.spot_i < 0).sum()}")
date = "2014-12-12"
day = s[s.date == date]
t0 = time.time()
sv, de = date_counts(2015, date, bool((day.period > 4).any()))
print(f"parse {time.time() - t0:.1f}s; shooter rows {len(sv)}, defender rows {len(de)}; qkeys {sorted(sv.qkey.unique())}")
g = Groups(day, sv)
print(f"shots {g.n}: exact {g.n_exact}, soft {g.n_soft}, no counts {g.n_none}, served beyond the play-by-play "
      f"{g.extra_served}")
tot = de.groupby("qkey").overall.sum()
pbp = day.groupby("qkey").size()
print("defender overall counts / attempts per quarter key:", (tot / pbp).round(4).to_dict())
