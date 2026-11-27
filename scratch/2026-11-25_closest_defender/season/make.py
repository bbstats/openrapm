"""The make-model test, ready for a season with no per-shot truth: only makes and the play-by-play.

A make model on the play-by-play inputs F (LightGBM) gives each shot a logit, fitted on other games (held out by game).
On the scored shots a small logistic layer is then fitted, held out by game in 5 folds, on that logit plus one set of
inputs at a time, each entered alone, times "a three" and times "at the rim".  Every set includes the play-by-play
range prior's chances, so a gain is only what the served counts add beyond the play-by-play.  Gains are per shot in
log loss, with standard errors clustered by game.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from base import F, clustered_se, lgb_params
from bands import game_folds


def base_logit(train: pd.DataFrame | None, s: pd.DataFrame, folds: int = 5, rounds: int = 400,
               feats=None) -> np.ndarray:
    """The play-by-play make model's logit for every shot of s: fitted on `train` (other dates), or, with
    train=None, cross-fitted on s itself by game."""
    import lightgbm as lgb
    feats = feats or F

    def fit(t):
        return lgb.train(lgb_params("binary"), lgb.Dataset(t[feats], t.made, categorical_feature=["spot_i", "ctx_i"]),
                         rounds)
    if train is not None:
        p = fit(train).predict(s[feats])
    else:
        fold = game_folds(s, folds, seed=5)
        p = np.zeros(len(s))
        for k in range(folds):
            p[fold == k] = fit(s[fold != k]).predict(s[fold == k][feats])
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def inter(X, s):
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    three = (s.value == 3).to_numpy(float)[:, None]
    rim = (s.spot == "rim").to_numpy(float)[:, None]
    return np.column_stack([X, X * three, X * rim])


def chances_inputs(Q, s, no_range=True):
    """Range chances as inputs: drop the 6+ ft column (the chances add to 1).  no_range=False drops "no range" too
    and scales the four ranges back to 1: where a group's counts fall short of its attempts, "no range" carries the
    shortfall, and a shooter's attempts in the quarter follow his makes (a leak; see placebo2.py)."""
    Q = np.asarray(Q, float)
    if not no_range and Q.shape[1] == 5:
        Q = Q[:, :4] / np.clip(Q[:, :4].sum(1, keepdims=True), 1e-12, None)
    keep = [0, 1, 2] + ([4] if Q.shape[1] == 5 and Q[:, 4].max() > 0.01 else [])
    return inter(Q[:, keep], s)


def distance_inputs(dist, s):
    d = np.asarray(dist, float)
    return inter(np.column_stack([np.minimum(d, 12), np.log1p(d), np.minimum(d, 2)]), s)


def layer(s: pd.DataFrame, off: np.ndarray, sets: dict, folds: int = 5) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    y = s.made.to_numpy()
    games = s.game_id.to_numpy()
    fold = game_folds(s, folds, seed=9)
    rows, per = [], {}
    base_name = next(iter(sets))
    for name, X in sets.items():
        Z = np.column_stack([X, off])
        mu, sd = Z.mean(0), Z.std(0) + 1e-9
        Z = (Z - mu) / sd
        pred = np.zeros(len(s))
        for k in range(folds):
            tr, te = fold != k, fold == k
            m = LogisticRegression(C=100.0, max_iter=3000).fit(Z[tr], y[tr])
            pred[te] = m.predict_proba(Z[te])[:, 1]
        pred = np.clip(pred, 1e-6, 1 - 1e-6)
        per[name] = -(y * np.log(pred) + (1 - y) * np.log(1 - pred))
        per["pred::" + name] = pred
        d = per[base_name] - per[name]
        rows.append(dict(inputs=name, shots=len(s), log_loss=per[name].mean(), gain=d.mean(),
                         gain_se_by_game=clustered_se(d, games) if name != base_name else 0.0))
    out = pd.DataFrame(rows)
    for ref in ("true distance", "true range"):
        if ref in per:
            g = float(out.loc[out.inputs == ref, "gain"].iloc[0])
            out[f"share_of_{ref.replace(' ', '_')}_gain"] = out.gain / g
    return out, per
