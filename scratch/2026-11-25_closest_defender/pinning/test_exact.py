"""Check exact_marginals against brute force on small cases.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/test_exact.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import exact_marginals  # noqa: E402

rng = np.random.default_rng(0)
for trial in range(20):
    n = rng.integers(1, 7)
    P = rng.dirichlet(np.ones(4), size=n)
    counts = np.bincount(rng.integers(0, 4, n), minlength=4)
    brute = np.zeros((n, 4))
    for combo in itertools.product(range(4), repeat=n):
        if not np.array_equal(np.bincount(combo, minlength=4), counts):
            continue
        w = np.prod([P[i, b] for i, b in enumerate(combo)])
        for i, b in enumerate(combo):
            brute[i, b] += w
    brute /= brute.sum(1, keepdims=True)
    got = exact_marginals(P, counts)
    assert np.allclose(got, brute, atol=1e-9), (trial, got, brute)
U = np.full((6, 4), 0.25)
print(exact_marginals(U, np.array([3, 2, 1, 0]))[0], "uniform should be 0.5 0.333 0.167 0")
print("ok")
