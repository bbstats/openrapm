"""The range prior that starts the per-quarter solve, three ways.

1. Trained on a per-shot log (truth): a LightGBM model of the range on the inputs F (base.py).  Exists only for
   2013-14 and 2014-15.
2. Truth-free, from the served counts alone: the shots whose range the counts force outright are the first labels; a
   model of the range on F is fitted to them; every shot is then placed given its counts and the model; the model is
   refitted on those placements (each shot weighted by its chance of each range); and so on until the placements
   settle.  This is expectation-maximization for a model whose only data are the counts.  Every fit is cross-fitted
   by game (the model that starts a shot's placement never saw that shot's placement).
3. Truth-free and cheapest: the prior is only the range mix by shot location and value, the same repeat with a table
   in place of the model.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from base import BANDS, F, K, Groups, lgb_params, pad5


def game_folds(s: pd.DataFrame, k: int, seed: int = 0) -> np.ndarray:
    u = np.array(sorted(s.game_id.unique()))
    f = np.random.default_rng(seed).permutation(len(u)) % k
    return s.game_id.map(dict(zip(u, f))).to_numpy()


def fit_truth(train: pd.DataFrame, rounds: int = 300):
    import lightgbm as lgb
    t = train[train.in_log]
    d = lgb.Dataset(t[F], t.band, categorical_feature=["spot_i", "ctx_i"])
    m = lgb.train(lgb_params(num_class=4), d, num_boost_round=rounds)
    return lambda s: pad5(m.predict(s[F]))


def _fit_soft(X: pd.DataFrame, Q: np.ndarray, rounds: int, floor: float = 1e-3):
    """A K-class model fitted to soft labels: each shot repeated once per outcome it may take, weighted by its
    chance of that outcome."""
    import lightgbm as lgb
    rows, labs = np.nonzero(Q > floor)
    d = lgb.Dataset(X.iloc[rows], labs, weight=Q[rows, labs], categorical_feature=["spot_i", "ctx_i"])
    return lgb.train(lgb_params(num_class=Q.shape[1]), d, num_boost_round=rounds)


def league_mix(s: pd.DataFrame, g: Groups) -> np.ndarray:
    """Every shot's prior = the served mix of its shot value over the whole set."""
    k = getattr(g, "k", K)
    tot = {2: np.zeros(k), 3: np.zeros(k)}
    val = s.value.to_numpy()
    for idx, c, exact in g.items:
        if c is not None:
            tot[int(val[idx[0]])] += c
    P = np.zeros((len(s), k))
    for v in (2, 3):
        P[val == v] = (tot[v] + 1) / (tot[v] + 1).sum()
    return P


def em_model(s: pd.DataFrame, g: Groups, iters: int = 8, folds: int = 2, rounds: int = 200, init: str = "forced",
             tol: float = 0.002, on_iter=None, start=None):
    """Truth-free range prior (way 2).  Returns the list of (P, Q, count log likelihood) per iteration; iteration 0
    is the model fitted on the forced shots alone (init='forced') or the league mix (init='flat')."""
    fold = game_folds(s, folds)
    X = s[F]
    hist = []
    if start is not None:
        P = start
    elif init == "flat":
        P = league_mix(s, g)
    else:
        f = g.forced()
        lab = np.zeros((len(s), g.k))
        for idx, c, exact in g.items:
            if exact and (c > 0).sum() == 1:
                lab[idx, int(np.argmax(c))] = 1.0
        P = np.zeros((len(s), g.k))
        for k in range(folds):
            tr = (fold != k) & f
            m = _fit_soft(X[tr], lab[tr], rounds)
            P[fold == k] = m.predict(X[fold == k])
    for it in range(iters + 1):
        t0 = time.time()
        Q, ll = g.place(P)
        hist.append((P, Q, ll))
        if on_iter:
            on_iter(it, P, Q, ll, time.time() - t0)
        if it == iters:
            break
        Pn = np.zeros_like(P)
        for k in range(folds):
            tr = fold != k
            m = _fit_soft(X[tr], Q[tr], rounds)
            Pn[fold == k] = m.predict(X[fold == k])
        change = float(np.abs(Pn - P).sum(1).mean() / 2)
        P = Pn
        if change < tol:
            Q, ll = g.place(P)
            hist.append((P, Q, ll))
            if on_iter:
                on_iter(it + 1, P, Q, ll, 0.0)
            break
    return hist


def em_table(s: pd.DataFrame, g: Groups, iters: int = 30, on_iter=None, cell=("spot_i", "value")):
    """Truth-free range prior, cheapest (way 3): the mix by shot location and value, refitted on the placements."""
    P = league_mix(s, g)
    key = s[list(cell)].astype(str).agg("|".join, axis=1).to_numpy()
    uk, inv = np.unique(key, return_inverse=True)
    hist = []
    for it in range(iters + 1):
        Q, ll = g.place(P)
        hist.append((P, Q, ll))
        if on_iter:
            on_iter(it, P, Q, ll, 0.0)
        if it == iters:
            break
        M = np.zeros((len(uk), K))
        np.add.at(M, inv, Q)
        M = (M + 0.5) / (M + 0.5).sum(1, keepdims=True)
        Pn = M[inv]
        if np.abs(Pn - P).sum(1).mean() / 2 < 1e-4:
            P = Pn
            Q, ll = g.place(P)
            hist.append((P, Q, ll))
            break
        P = Pn
    return hist
