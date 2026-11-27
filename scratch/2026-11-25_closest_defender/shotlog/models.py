"""Shared model pieces for questions 4 to 6: held-out-by-game LightGBM fits and padded encodings of a player's habit
computed from training games only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from common import OUT, D, O, bio, floor, joined, group_folds


def team_removed(J: pd.DataFrame, r: np.ndarray) -> np.ndarray:
    """r minus the defending team's mean r in the same zone and half of the season (odd or even games), so a
    defender's number is measured against his own teammates, not against the league."""
    df = pd.DataFrame({"t": J.def_team.to_numpy(), "z": J.zone.to_numpy(), "h": J.game_no.to_numpy() % 2, "r": r})
    return r - df.groupby(["t", "z", "h"]).r.transform("mean").to_numpy()

ZONE = {"rim": 0, "paint": 0, "mid": 1, "long_two": 1, "corner_three": 2, "above_break_three": 2}
ZONE_NAMES = ["rim and paint", "mid and long two", "three"]


def shot_table() -> pd.DataFrame:
    """The ok shots in the long table's order (shot = row number), with the play-by-play inputs."""
    j = joined()
    J = j[j.ok].reset_index(drop=True)
    b = bio()
    J["s_h"] = J.shooter.map(b.height).fillna(78)
    J["s_w"] = J.shooter.map(b.weight).fillna(215)
    J["s_pos"] = J.shooter.map(b.pos).fillna(2)
    dh = np.stack([J[c].map(b.height).fillna(78).to_numpy() for c in D], 1)
    oh = np.stack([J[c].map(b.height).fillna(78).to_numpy() for c in O], 1)
    dp = np.stack([J[c].map(b.pos).fillna(2).to_numpy() for c in D], 1)
    J["d5_h_mean"] = dh.mean(1)
    J["d5_h_max"] = dh.max(1)
    J["d5_centers"] = (dp == 3).sum(1)
    J["o5_h_mean"] = oh.mean(1)
    J["s_h_vs_o5"] = J.s_h - J.o5_h_mean
    J["spot_i"] = J.spot.map({s: i for i, s in enumerate(ZONE)}).astype(int)
    J["ctx_i"] = J.context.map({c: i for i, c in enumerate(
        ["putback", "second_chance", "transition", "early", "s7_14", "s14_20", "s20_plus"])}).fillna(4).astype(int)
    J["zone"] = J.spot.map(ZONE).astype(int)
    J["fold"] = group_folds(J.game_id)
    teams = floor()[["game_id", "home_id", "away_id"]].drop_duplicates("game_id").set_index("game_id")
    h = J.game_id.map(teams.home_id).to_numpy()
    a = J.game_id.map(teams.away_id).to_numpy()
    J["def_team"] = np.where(J.shooter_team.to_numpy() == h, a, h).astype("int64")
    J["blocked"] = (J.blocker_id > 0).astype(int)
    J["fouled"] = (J.fouler_id > 0).astype(int)
    return J


PBP = ["x", "y", "shot_dist", "spot_i", "ctx_i", "value", "period", "prev_clock", "s_h", "s_w", "s_pos",
       "d5_h_mean", "d5_h_max", "d5_centers", "o5_h_mean", "s_h_vs_o5"]


def fit_oof(X: np.ndarray, y: np.ndarray, fold: np.ndarray, game: np.ndarray, objective: str, num_class=None,
            lr=0.05, rounds=3000, seed=0) -> np.ndarray:
    """Held out by game (5 folds); within each, one game-level eighth of the training games picks the rounds."""
    params = dict(objective=objective, learning_rate=lr, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, num_threads=3, verbose=-1, seed=seed)
    if num_class:
        params["num_class"] = num_class
    out = np.zeros((len(y), num_class) if num_class else len(y))
    for k in range(5):
        tr = fold != k
        g = np.unique(game[tr])
        rng = np.random.default_rng(100 + k)
        val = np.isin(game, rng.choice(g, len(g) // 8, replace=False)) & tr
        fit = tr & ~val
        d1 = lgb.Dataset(X[fit], y[fit])
        d2 = lgb.Dataset(X[val], y[val], reference=d1)
        bst = lgb.train(params, d1, rounds, valid_sets=[d2], callbacks=[lgb.early_stopping(50, verbose=False)])
        out[fold == k] = bst.predict(X[fold == k], num_iteration=bst.best_iteration)
    return out


def encode(key_long, w_est, w_apply, value_shot, game_shot, train_shot, pad):
    """A padded habit per key (a player, or a player and zone), from training shots only, applied to every shot.

    key_long, w_est, w_apply: arrays of length 5n (five candidates a shot) or n (one key a shot).  The habit of key
    c is sum(w_est * value) / (sum(w_est) + pad) over training shots; a training shot reads it with its own game taken
    out, a held-out shot reads it whole.  A shot's feature is sum over its candidates of w_apply * habit."""
    n = len(value_shot)
    per = len(key_long) // n
    s = np.repeat(np.arange(n), per)
    codes, _ = pd.factorize(key_long)
    gcodes, _ = pd.factorize(game_shot)
    tr = train_shot[s]
    wv = w_est * value_shot[s]
    m = codes.max() + 1
    S = np.bincount(codes[tr], weights=wv[tr], minlength=m)
    N = np.bincount(codes[tr], weights=w_est[tr], minlength=m)
    df = pd.DataFrame({"c": codes[tr], "g": gcodes[s][tr], "wv": wv[tr], "w": w_est[tr]})
    pg = df.groupby(["c", "g"])[["wv", "w"]].sum()
    idx = pd.MultiIndex.from_arrays([codes, gcodes[s]])
    own = pg.reindex(idx).fillna(0).to_numpy().copy()
    own[~tr] = 0
    hab = (S[codes] - own[:, 0]) / (N[codes] - own[:, 1] + pad)
    return (w_apply * hab).reshape(n, per).sum(1)


def encode_all_folds(key_long, w_est, w_apply, value_shot, game_shot, fold, pad):
    """One feature column per held-out fold k (habits learned without fold k), for fit_by_fold."""
    return {k: encode(key_long, w_est, w_apply, value_shot, game_shot, fold != k, pad) for k in range(5)}


def fit_by_fold(base_X, extra: list, y, fold, game, objective, num_class=None, lr=0.05, rounds=3000):
    """Like fit_oof, but each fold k reads its own columns extra[i][k] (habits learned without fold k)."""
    params = dict(objective=objective, learning_rate=lr, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, num_threads=3, verbose=-1, seed=0)
    if num_class:
        params["num_class"] = num_class
    out = np.zeros((len(y), num_class) if num_class else len(y))
    for k in range(5):
        X = np.column_stack([base_X] + [e[k] for e in extra]) if extra else base_X
        tr = fold != k
        g = np.unique(game[tr])
        rng = np.random.default_rng(100 + k)
        val = np.isin(game, rng.choice(g, len(g) // 8, replace=False)) & tr
        fit = tr & ~val
        d1 = lgb.Dataset(X[fit], y[fit])
        d2 = lgb.Dataset(X[val], y[val], reference=d1)
        bst = lgb.train(params, d1, rounds, valid_sets=[d2], callbacks=[lgb.early_stopping(50, verbose=False)])
        out[fold == k] = bst.predict(X[fold == k], num_iteration=bst.best_iteration)
    return out


def logloss(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def mlogloss(P, yi):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(yi)), yi], 1e-9, 1))))


def split_half(key, value, weight, half, min_w):
    """Per key: weighted mean of value in each half; correlation across keys with at least min_w weight in both,
    the between-half covariance (a noise-free variance of the habit), and counts."""
    df = pd.DataFrame({"k": key, "v": value * weight, "w": weight, "w2": weight ** 2, "h": half})
    g = df.groupby(["k", "h"])[["v", "w", "w2"]].sum().unstack("h")
    m0 = g[("v", 0)] / g[("w", 0)]
    m1 = g[("v", 1)] / g[("w", 1)]
    keep = (g[("w", 0)] >= min_w) & (g[("w", 1)] >= min_w)
    a, b = m0[keep], m1[keep]
    r = float(np.corrcoef(a, b)[0, 1]) if keep.sum() > 3 else np.nan
    cov = float(np.cov(a, b)[0, 1]) if keep.sum() > 3 else np.nan
    return dict(players=int(keep.sum()), median_weight_per_half=float(np.median(np.minimum(g[("w", 0)][keep], g[("w", 1)][keep]))) if keep.sum() else np.nan,
                split_half_r=r, spearman_brown=2 * r / (1 + r) if r == r else np.nan,
                true_sd=float(np.sqrt(cov)) if cov == cov and cov > 0 else 0.0,
                observed_sd=float(np.sqrt(0.5 * (a.var() + b.var()))) if keep.sum() > 3 else np.nan)
