"""exact_multi against brute force on small cases, and against the single-field solver.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/test_multi.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fcommon import exact_marginals, exact_multi  # noqa: E402

rng = np.random.default_rng(0)
for trial in range(30):
    n = int(rng.integers(1, 6))
    Ks = [int(rng.integers(2, 5)), int(rng.integers(2, 4))]
    C = int(np.prod(Ks))
    P = rng.dirichlet(np.ones(C), size=n)
    labels = rng.integers(0, C, n)
    a = np.array([np.unravel_index(l, Ks) for l in labels])
    counts = [np.bincount(a[:, f], minlength=Ks[f]) for f in range(2)]
    brute = np.zeros((n, C))
    for combo in itertools.product(range(C), repeat=n):
        u = np.array([np.unravel_index(l, Ks) for l in combo])
        if all(np.array_equal(np.bincount(u[:, f], minlength=Ks[f]), counts[f]) for f in range(2)):
            w = np.prod([P[i, l] for i, l in enumerate(combo)])
            for i, l in enumerate(combo):
                brute[i, l] += w
    brute /= brute.sum(1, keepdims=True)
    got = exact_multi(P, Ks, counts)
    assert np.allclose(got, brute, atol=1e-9), (trial, got, brute)
for trial in range(20):
    n = int(rng.integers(1, 8))
    P = rng.dirichlet(np.ones(5), size=n)
    c = np.bincount(rng.integers(0, 5, n), minlength=5)
    assert np.allclose(exact_multi(P, [5], [c]), exact_marginals(P, c), atol=1e-9)
print("ok")
