"""The closest defender: a prior over the five defenders on the floor (the `shotlog` agent's box_bio design), the
chances that tracking's shot distance is under 6, under 10 or over 15 ft, and the per-quarter fit to the served
defender counts.

Prior inputs, every one known before the result and available in every season since 1997:
    the shot      dist_c, ax_c, y_c, spot_i, ctx_i, value, period; the shooter's height, weight, position, and his
                  height rank among his five
    the defender  height, weight, position, and against the shooter: height and weight differences, same position,
                  position gap, height rank among the five and its gap to the shooter's, nearest in height
    box score     the defender's season minutes and per-36 blocks, fouls, defensive rebounds, steals with this game
                  left out, and each as a share of the five
A softmax over the five (LightGBM, the gradient p - y), as in shotlog/q2_proxy.py.  Positions: the most common
box-score position over his starts that season; a player who never started takes the nearest by height.

The fit to the counts: iterative proportional fitting over all the quarter-games of a date at once, so that each
defender's expected attempts in each category (Overall, 3 Pointers, 2 Pointers = Overall less 3 Pointers, tracking's
shot distance under 6, under 10, over 15 ft) match his served count.  A sixth candidate, "no defender", takes what
the served counts leave of a team's attempts (2024-25 on, about 1 to 2%); with exact counts it ends near 0.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from base import CATS, D, O, ROOT, lgb_params

SHOT = ["dist_c", "ax_c", "y_c", "spot_i", "ctx_i", "value", "period", "s_h", "s_w", "s_pos", "s_hrank"]
DEF = ["d_h", "d_w", "d_pos", "dh_diff", "dh_abs", "dw_diff", "same_pos", "pos_gap", "d_hrank", "d_h_vs5", "rank_gap",
       "rank_abs", "is_nearest_h"]
BOX = ["d_season_min", "d_blk36", "d_pf36", "d_dreb36", "d_stl36", "d_blk36_share5", "d_pf36_share5",
       "d_dreb36_share5", "d_stl36_share5", "d_season_min_share5"]
COLS = SHOT + DEF + BOX
POS = {"G": 1, "F": 2, "C": 3}


@lru_cache(None)
def box_lines(season: int) -> pd.DataFrame:
    parts = []
    for p in sorted((ROOT / "data/raw/box" / str(season)).glob("*.parquet")):
        parts.append(pd.read_parquet(p, columns=["gameId", "personId", "position", "minutes", "blocks",
                                                 "foulsPersonal", "reboundsDefensive", "steals"]))
    b = pd.concat(parts, ignore_index=True)
    mm = b.minutes.fillna("").astype(str).str.partition(":")
    b["min"] = pd.to_numeric(mm[0], errors="coerce").fillna(0) + pd.to_numeric(mm[2], errors="coerce").fillna(0) / 60
    b = b.rename(columns={"gameId": "game_id", "personId": "pid", "foulsPersonal": "pf", "reboundsDefensive": "dreb",
                          "blocks": "blk", "steals": "stl"})
    b["pid"] = b.pid.astype("int64")
    b["game_id"] = b.game_id.astype(str).str.zfill(10)
    return b[b["min"] > 0]


@lru_cache(None)
def bio(season: int) -> pd.DataFrame:
    from openrapm.data.bio import player_bio
    from openrapm.data.config import load_config
    b = player_bio(load_config())[["player_id", "height", "weight"]].copy()
    lines = box_lines(season)
    st = lines[lines.position.isin(list(POS))]
    mode = st.groupby("pid").position.agg(lambda s: s.value_counts().index[0]).map(POS)
    b["pos"] = b.player_id.map(mode)
    b["height"] = b.height.fillna(b.height.median())
    b["weight"] = b.weight.fillna(b.weight.median())
    med = b.dropna(subset=["pos"]).groupby("pos").height.median()
    nearest = b.height.apply(lambda h: (med - h).abs().idxmin())
    b["pos"] = b.pos.fillna(nearest).astype(int)
    return b.drop_duplicates("player_id").set_index("player_id")


@lru_cache(None)
def rates_leave_game_out(season: int) -> pd.DataFrame:
    b = box_lines(season)
    cols = ["min", "blk", "pf", "dreb", "stl"]
    tot = b.groupby("pid")[cols].sum()
    g = b.groupby(["game_id", "pid"])[cols].sum()
    rest = tot.reindex(g.index.get_level_values("pid")).to_numpy() - g.to_numpy()
    r = pd.DataFrame(rest, index=g.index, columns=cols)
    m = r["min"].clip(lower=1)
    out = pd.DataFrame({"season_min": r["min"]}, index=g.index)
    for c in ["blk", "pf", "dreb", "stl"]:
        out[f"{c}36"] = 36 * r[c] / m
    return out


def long_frame(s: pd.DataFrame, season: int) -> np.ndarray:
    """(n*5) x len(COLS) inputs, five rows a shot in the order d1..d5."""
    b = bio(season)
    n = len(s)
    cand = s[D].to_numpy()
    h = b.height.reindex(cand.ravel()).fillna(78).to_numpy().reshape(n, 5)
    w = b.weight.reindex(cand.ravel()).fillna(215).to_numpy().reshape(n, 5)
    p = b.pos.reindex(cand.ravel()).fillna(2).to_numpy().reshape(n, 5)
    sh = s.shooter.to_numpy()
    s_h = b.height.reindex(sh).fillna(78).to_numpy()
    s_w = b.weight.reindex(sh).fillna(215).to_numpy()
    s_p = b.pos.reindex(sh).fillna(2).to_numpy()
    oh = b.height.reindex(s[O].to_numpy().ravel()).fillna(78).to_numpy().reshape(n, 5)
    s_rank = (oh < s_h[:, None]).sum(1)
    d_rank = h.argsort(1).argsort(1)
    X = {}
    for c in ["dist_c", "ax_c", "y_c", "spot_i", "ctx_i", "value", "period"]:
        X[c] = np.repeat(s[c].to_numpy(float), 5)
    X["s_h"], X["s_w"], X["s_pos"] = np.repeat(s_h, 5), np.repeat(s_w, 5), np.repeat(s_p, 5)
    X["s_hrank"] = np.repeat(s_rank, 5)
    X["d_h"], X["d_w"], X["d_pos"] = h.ravel(), w.ravel(), p.ravel()
    X["dh_diff"] = (h - s_h[:, None]).ravel()
    X["dh_abs"] = np.abs(X["dh_diff"])
    X["dw_diff"] = (w - s_w[:, None]).ravel()
    X["same_pos"] = (p == s_p[:, None]).ravel().astype(float)
    X["pos_gap"] = (p - s_p[:, None]).ravel()
    X["d_hrank"] = d_rank.ravel()
    X["d_h_vs5"] = (h - h.mean(1, keepdims=True)).ravel()
    X["rank_gap"] = (d_rank - s_rank[:, None]).ravel()
    X["rank_abs"] = np.abs(X["rank_gap"])
    best = np.abs(h - s_h[:, None])
    X["is_nearest_h"] = (best == best.min(1, keepdims=True)).ravel().astype(float)
    r = rates_leave_game_out(season)
    key = pd.MultiIndex.from_arrays([np.repeat(s.game_id.to_numpy(), 5), cand.ravel()])
    rr = r.reindex(key)
    for c in r.columns:
        X["d_" + c] = rr[c].fillna(0).to_numpy()
    for c in ["blk36", "pf36", "dreb36", "stl36", "season_min"]:
        v = X["d_" + c].reshape(n, 5)
        X["d_" + c + "_share5"] = (v / np.clip(v.sum(1, keepdims=True), 1e-6, None)).ravel()
    return np.column_stack([X[c] for c in COLS]).astype(np.float32)


def _softmax5(raw):
    r = raw.reshape(-1, 5)
    r = r - r.max(1, keepdims=True)
    e = np.exp(r)
    return (e / e.sum(1, keepdims=True)).ravel()


def _obj(preds, data):
    p = _softmax5(preds)
    return p - data.get_label(), np.maximum(p * (1 - p), 1e-6)


def trainable(s: pd.DataFrame) -> np.ndarray:
    """Shots whose true closest defender is one of the five on the floor."""
    return (s.in_log & s.valid & (s[D].to_numpy() == s.def_id.to_numpy()[:, None]).any(1)).to_numpy()


def fit_prior(s, season=None, seed: int = 0):
    """s, season: one season's shots; or s = a list of (shots, season) pairs fitted together."""
    import lightgbm as lgb
    pairs = s if isinstance(s, list) else [(s, season)]
    Xs, ys, gs = [], [], []
    for t, sea in pairs:
        t = t[trainable(t)].reset_index(drop=True)
        Xs.append(long_frame(t, sea))
        ys.append((t[D].to_numpy() == t.def_id.to_numpy()[:, None]).ravel().astype(float))
        gs.append(np.repeat(t.game_id.to_numpy(), 5))
    X, y, g5 = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
    games = pd.unique(g5)          # in order of first appearance, as the one-season version had it
    rng = np.random.default_rng(seed)
    val = np.isin(g5, rng.choice(games, size=len(games) // 8, replace=False))
    params = dict(objective=_obj, learning_rate=0.1, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=3, verbose=-1, seed=seed)
    dfit = lgb.Dataset(X[~val], y[~val], init_score=np.zeros((~val).sum()), free_raw_data=False)
    dval = lgb.Dataset(X[val], y[val], init_score=np.zeros(val.sum()), reference=dfit)

    def ll(preds, data):
        p = _softmax5(preds).reshape(-1, 5)
        t = data.get_label().reshape(-1, 5)
        return "ll5", float(-np.mean(np.log((p * t).sum(1) + 1e-12))), False
    bst = lgb.train(params, dfit, 1500, valid_sets=[dval], feval=ll,
                    callbacks=[lgb.early_stopping(40, verbose=False)])
    return bst


def prior(bst, s: pd.DataFrame, season: int) -> np.ndarray:
    raw = bst.predict(long_frame(s, season), num_iteration=bst.best_iteration, raw_score=True)
    return _softmax5(raw).reshape(-1, 5)


MEM_F = ["spot_i", "dist_c", "ax_c", "y_c", "three"]


def fit_membership(s: pd.DataFrame):
    """Chances that tracking's shot distance is under 6, under 10, over 15 ft, from the play-by-play's shot."""
    import lightgbm as lgb
    t = s[s.in_log & s.log_dist.notna()]
    models = {}
    for name, lab in [("lt6", t.log_dist < 6), ("lt10", t.log_dist < 10), ("gt15", t.log_dist > 15)]:
        d = lgb.Dataset(t[MEM_F], lab.astype(int), categorical_feature=["spot_i"])
        models[name] = lgb.train(lgb_params("binary"), d, num_boost_round=200)
    return models


def membership(models, s: pd.DataFrame) -> dict:
    m = {k: v.predict(s[MEM_F]) for k, v in models.items()}
    m["overall"] = np.ones(len(s))
    m["three"] = (s.value == 3).to_numpy(float)
    m["two"] = (s.value == 2).to_numpy(float)
    return m


def fit_counts(s: pd.DataFrame, X0: np.ndarray, mem: dict, served: pd.DataFrame, iters: int = 60,
               none_prior: float = 1e-3):
    """X0: n x 5 prior over d1..d5; served: qkey, player, CATS.  Returns n x 6 chances (the sixth: no defender)."""
    n = len(s)
    qk = s.qkey.to_numpy()
    cand = s[D].to_numpy()
    keys_p = pd.MultiIndex.from_arrays([np.repeat(qk, 5), cand.ravel()])
    keys_n = pd.MultiIndex.from_arrays([qk, (s.game_id + "|" + s.team.astype(str)).to_numpy()])
    up, ip = np.unique(keys_p.to_flat_index().astype(str), return_inverse=True)
    un, inn = np.unique(keys_n.to_flat_index().astype(str), return_inverse=True)
    KI = np.column_stack([ip.reshape(n, 5), len(up) + inn])
    nk = len(up) + len(un)
    sv = served.set_index(["qkey", "player"])[CATS]
    T = {}
    pk = pd.MultiIndex.from_arrays([np.repeat(qk, 5), cand.ravel()])
    tp = sv.reindex(pk).fillna(0).to_numpy()         # per (shot, slot): that defender's served counts
    for j, c in enumerate(CATS):
        t = np.zeros(nk)
        t[ip] = tp[:, j]                               # every row of a key carries the same value
        # "no defender": the side's expected attempts in the category less its defenders' served counts
        side_exp = np.bincount(inn, weights=mem[c], minlength=len(un))
        side_players = pd.DataFrame({"k": np.repeat(inn, 5), "p": ip, "v": tp[:, j]}).drop_duplicates(["k", "p"])
        side_served = side_players.groupby("k").v.sum().reindex(range(len(un))).fillna(0).to_numpy()
        t[len(up):] = np.clip(side_exp - side_served, 0, None)
        T[c] = t
        if c == "overall":
            uncounted = side_served[inn] == 0      # a game-quarter side with no served counts at all
    for c in CATS:                                 # those sides are left on the prior below; no target for them
        T[c][len(up):][np.bincount(inn[uncounted], minlength=len(un)) > 0] = 0.0
    X = np.column_stack([X0 * (1 - none_prior), np.full(n, none_prior)])
    for _ in range(iters):
        for c in CATS:
            m = mem[c]
            E = np.bincount(KI.ravel(), weights=(X * m[:, None]).ravel(), minlength=nk)
            f = np.clip((T[c] + 1e-3) / (E + 1e-3), 1e-3, 1e3)
            if c in ("lt6", "lt10", "gt15"):
                f[len(up):] = 1.0     # "no defender" is set by the exact categories only (membership is a chance)
            X = X * f[KI] ** m[:, None]
            X = np.maximum(X, 1e-12)
            X /= X.sum(1, keepdims=True)
    X[uncounted] = np.column_stack([X0[uncounted], np.zeros(uncounted.sum())])
    return X


def five(X6: np.ndarray) -> np.ndarray:
    X = X6[:, :5]
    return X / X.sum(1, keepdims=True)
