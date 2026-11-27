"""Shared pieces for the tracking-fields job: the two complete shot logs, the site's ranges of each field, game folds,
the count-conditioned placement (single field and joint), and the two-stage make model.

Shots: every logged attempt of 2013-14 (season 2014) and 2014-15 (season 2015), matched to the play-by-play.
Play-by-play inputs, known before the result: shot location (spot, |x|, y, shot distance), how the possession reached
the shot (context, the pipeline's own shot-clock rebuild), shot value, period, and the clock of the row BEFORE the
shot (trap 1).  Inside 10 ft the play-by-play distance and x, y are cut to 0-6 / 6-10 ft (trap 2: scorers log makes
nearer the rim).  The shot-type text is never used.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, sparse  # noqa: E402

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "shared"
sys.path.insert(0, str(HERE.parent / "pinning"))
from common import exact_marginals, soft_marginals  # noqa: E402,F401

SPOTS = ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]
CONTEXTS = ["putback", "second_chance", "transition", "early", "s7_14", "s14_20", "s20_plus"]
PBP = ["spot_i", "ctx_i", "pdist", "pax", "py", "three", "period", "clock_prev"]
PBP_NOCTX = [f for f in PBP if f != "ctx_i"]

# the site's ranges of each field, as the log defines them (checked against the site's own counts in f6_agree.py)
FIELDS = {
    "range": ["0-2 ft", "2-4 ft", "4-6 ft", "6+ ft"],
    "dribbles": ["0", "1", "2", "3-6", "7+"],
    "touch": ["under 2 s", "2-6 s", "6+ s"],
    "clock": ["24-22", "22-18", "18-15", "15-7", "7-4", "4-0", "off"],
    "general": ["catch and shoot", "pull-up", "under 10 ft", "other 10 ft+"],
}


def site_classes(s: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=s.index)
    out["c_range"] = np.searchsorted([2.0, 4.0, 6.0], s.def_dist.to_numpy(), side="right")
    d = s.dribbles.to_numpy()
    out["c_dribbles"] = np.select([d == 0, d == 1, d == 2, d <= 6], [0, 1, 2, 3], 4)
    t = s.touch_time.to_numpy()
    out["c_touch"] = np.select([t < 2, t < 6], [0, 1], 2)
    c = s.shot_clock.to_numpy()
    out["c_clock"] = np.where(np.isnan(c), 6, np.select([c >= 22, c >= 18, c >= 15, c >= 7, c >= 4], [0, 1, 2, 3, 4], 5))
    far = s.log_dist.to_numpy() >= 10
    out["c_general"] = np.select([far & (d == 0) & (t <= 2), far & (d >= 1), ~far], [0, 1, 2], 3)
    return out


def load(season: int) -> pd.DataFrame:
    s = pd.read_parquet(SHARED / f"shotlog_{season}_full_joined.parquet")
    floor = pd.read_parquet(SHARED / f"floor_{season}_RS.parquet",
                            columns=["game_id", "action_number", "action_type", "clock_s"])
    floor["clock_prev"] = floor.groupby("game_id").clock_s.shift(1)
    floor = floor[floor.action_type.isin(["Made Shot", "Missed Shot"])].drop_duplicates(["game_id", "action_number"])
    s = s.merge(floor[["game_id", "action_number", "clock_prev"]], on=["game_id", "action_number"], how="left")
    s["clock_prev"] = s.clock_prev.fillna(s.clock_s)
    s = s[s.made.notna() & s.value.isin([2, 3])].reset_index(drop=True)
    s["made"] = s.made.astype(int)
    s["value"] = s.value.astype(int)
    s["period"] = s.period.astype(int)
    s["quarter"] = np.minimum(s.period, 5)                 # every overtime together, as game less quarters gives
    s["spot_i"] = s.spot.map({k: i for i, k in enumerate(SPOTS)}).fillna(-1).astype(int)
    s["ctx_i"] = s.context.map({k: i for i, k in enumerate(CONTEXTS)}).fillna(-1).astype(int)
    s["three"] = (s.value == 3).astype(int)
    near = s.shot_dist < 10
    s["pdist"] = np.where(near, np.where(s.shot_dist < 6, 3.0, 8.0), s.shot_dist)
    s["pax"] = np.where(near, np.nan, s.x.abs())
    s["py"] = np.where(near, np.nan, s.y)
    s["group"] = np.where(s.value == 3, 2, np.where(s.spot == "rim", 0, 1))    # rim, other twos, threes
    s["fold"] = s.game_id.map(lambda g: int(g) * 2654435761 % 2 ** 32 % 5).astype(int)
    s["season"] = season
    # a logged touch time of exactly 0 (or below) goes with the result, differently in each season (f8_seasons.py:
    # threes with touch 0 went in 70% of the time in 2013-14 and 15% in 2014-15), so a cleaned copy treats it as unknown
    s["touch_nz"] = s.touch_time.where(s.touch_time > 0)
    return pd.concat([s, site_classes(s)], axis=1)


# ---------------------------------------------------------------- priors and placement
def cats(features):
    return [c for c in ("spot_i", "ctx_i") if c in features]


def lgb_params(objective="multiclass", num_class=None):
    p = dict(objective=objective, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=3, verbose=-1, seed=7)
    if num_class:
        p["num_class"] = num_class
    return p


def oof_prior(s: pd.DataFrame, label: str, K: int, features=PBP, extra=None, rounds=250) -> np.ndarray:
    """Each shot's chance of each class from a play-by-play model fitted on the other four folds of games."""
    import lightgbm as lgb
    X = s[features].copy()
    if extra is not None:
        for j in range(extra.shape[1]):
            X[f"x{j}"] = extra[:, j]
    out = np.zeros((len(s), K))
    for k in range(5):
        tr, te = (s.fold != k).to_numpy(), (s.fold == k).to_numpy()
        m = lgb.train(lgb_params("multiclass", K), lgb.Dataset(X[tr], s[label][tr],
                                                                categorical_feature=cats(features)), rounds)
        out[te] = m.predict(X[te])
    return out


def solve(s: pd.DataFrame, P: np.ndarray, counts_of, keys=("game_id", "shooter", "value", "quarter")) -> np.ndarray:
    """Each shot's chances given the counts of its group: exact when the counts add up to the group's shots, else
    proportional fitting toward the counts scaled to the group; groups with no counts keep the prior."""
    out = P.copy()
    for key, idx in s.groupby(list(keys)).indices.items():
        c = counts_of(key, idx)
        if c is None or c.sum() == 0:
            continue
        if c.sum() == len(idx):
            if len(idx) == 1:
                out[idx] = (np.arange(P.shape[1]) == int(np.argmax(c))).astype(float)
            else:
                out[idx] = exact_marginals(P[idx], c)
        else:
            out[idx] = soft_marginals(P[idx], c)
    return out


def own_counts(cls: np.ndarray, K: int):
    def f(key, idx):
        return np.bincount(cls[idx], minlength=K)
    return f


def moved_counts(s: pd.DataFrame, cls: np.ndarray, K: int):
    """Placebo: each shooter's counts for quarter q taken from his quarter q-1 (q1 from q4, overtime from q4)."""
    table = {}
    for key, idx in s.groupby(["game_id", "shooter", "value", "quarter"]).indices.items():
        table[key] = np.bincount(cls[idx], minlength=K)

    def f(key, idx):
        g, p, v, q = key
        src = 4 if q in (1, 5) else q - 1
        return table.get((g, p, v, src))
    return f


def forced_share(s: pd.DataFrame, cls: np.ndarray, K: int, keys=("game_id", "shooter", "value", "quarter")):
    f = np.zeros(len(s), bool)
    for key, idx in s.groupby(list(keys)).indices.items():
        c = np.bincount(cls[idx], minlength=K)
        f[idx] = (c > 0).sum() == 1
    return f


def exact_multi(P: np.ndarray, Ks: list[int], counts: list[np.ndarray]) -> np.ndarray:
    """Joint placement under several fields' counts at once.  P is n x prod(Ks), each shot's chance of each crossed
    class (row-major over the fields); counts[f] is field f's counts, each adding up to n.  Exact, by forward and
    backward sums over the tensor of every field's count vector."""
    n = P.shape[0]
    offs = np.cumsum([0] + [len(c) for c in counts])[:-1]
    shape = tuple(np.concatenate([np.asarray(c, int) + 1 for c in counts]))
    D = len(shape)
    classes = list(np.ndindex(*Ks))
    axes = [tuple(int(offs[f] + a[f]) for f in range(len(Ks))) for a in classes]

    def up(F, ax):
        G = np.zeros_like(F)
        src, dst = [slice(None)] * D, [slice(None)] * D
        for a in ax:
            src[a], dst[a] = slice(0, shape[a] - 1), slice(1, shape[a])
        G[tuple(dst)] = F[tuple(src)]
        return G

    def down(F, ax):
        G = np.zeros_like(F)
        src, dst = [slice(None)] * D, [slice(None)] * D
        for a in ax:
            src[a], dst[a] = slice(1, shape[a]), slice(0, shape[a] - 1)
        G[tuple(dst)] = F[tuple(src)]
        return G

    fwd = [np.zeros(shape)]
    fwd[0][(0,) * D] = 1.0
    for i in range(n):
        F = sum(up(fwd[-1], ax) * P[i, j] for j, ax in enumerate(axes) if P[i, j] > 0)
        fwd.append(F / F.sum())
    bwd = [None] * (n + 1)
    R = np.zeros(shape)
    R[(0,) * D] = 1.0
    bwd[n] = R
    for i in range(n - 1, -1, -1):
        R = sum(up(bwd[i + 1], ax) * P[i, j] for j, ax in enumerate(axes) if P[i, j] > 0)
        bwd[i] = R / R.sum()
    out = np.zeros_like(P)
    flip = tuple(slice(None, None, -1) for _ in range(D))
    for i in range(n):
        F, Rf = fwd[i], bwd[i + 1][flip]
        for j, ax in enumerate(axes):
            if P[i, j] > 0:
                out[i, j] = P[i, j] * float((F * down(Rf, ax)).sum())
    tot = out.sum(1, keepdims=True)
    return out / np.where(tot > 0, tot, 1)


# ---------------------------------------------------------------- make model
def base_logits(s: pd.DataFrame, features=PBP, rounds=300):
    """Play-by-play make model, LightGBM.  Returns {excluded folds (frozenset): logits for every shot}, for the
    models fitted without fold k (5) and without folds j and k (10), so a stage-two fit never sees a base logit that
    was fitted on its own test fold."""
    import lightgbm as lgb
    out = {}
    combos = [frozenset([k]) for k in range(5)] + [frozenset([j, k]) for j in range(5) for k in range(j + 1, 5)]
    for ex in combos:
        tr = ~s.fold.isin(ex).to_numpy()
        m = lgb.train(lgb_params("binary"), lgb.Dataset(s[features][tr], s.made[tr],
                                                        categorical_feature=cats(features)), rounds)
        p = np.clip(m.predict(s[features]), 1e-5, 1 - 1e-5)
        out[ex] = np.log(p / (1 - p))
    return out


def nested_offset(s, base, k):
    """Base logits for outer test fold k: test rows from the model without k; each training row (fold j) from the
    model without j and k."""
    off = base[frozenset([k])].copy()
    for j in range(5):
        if j != k:
            m = (s.fold == j).to_numpy()
            off[m] = base[frozenset([j, k])][m]
    return off


def shooter_matrix(s: pd.DataFrame, index=None):
    keys = s.shooter.astype(str) + "_" + s.value.astype(str)
    if index is None:
        index = {k: i for i, k in enumerate(sorted(keys.unique()))}
    col = keys.map(index).fillna(-1).astype(int).to_numpy()
    ok = col >= 0
    M = sparse.csr_matrix((np.ones(ok.sum()), (np.where(ok)[0], col[ok])), shape=(len(s), len(index)))
    return M, index


def by_group(Z: np.ndarray, group: np.ndarray) -> sparse.csr_matrix:
    """Each column of Z separately for rim shots, other twos and threes."""
    blocks = [Z * (group == g)[:, None] for g in range(3)]
    return sparse.csr_matrix(np.column_stack(blocks + [(group == g).astype(float)[:, None] for g in range(3)]))


def fit_logistic(X, y, offset, penalty, w0=None):
    def f(w):
        z = offset + X @ w
        p = 1 / (1 + np.exp(-z))
        ll = np.sum(np.logaddexp(0, z) - y * z)
        return ll + 0.5 * np.sum(penalty * w * w), X.T @ (p - y) + penalty * w
    w0 = np.zeros(X.shape[1]) if w0 is None else w0
    r = optimize.minimize(f, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=2000))
    return r.x


def logloss(y, z):
    return np.logaddexp(0, z) - y * z


SHOOTER_PENALTY = 20.0
FIELD_PENALTY = 1.0


def heldout_losses(s: pd.DataFrame, base, Z: np.ndarray | None) -> np.ndarray:
    """Per-shot log loss, held out by game in 5 folds: offset = base logit (nested), plus a shooter term (per shooter
    and shot value, ridge) and the field inputs Z (by rim / other twos / threes, light ridge)."""
    y = s.made.to_numpy().astype(float)
    S, _ = shooter_matrix(s)
    blocks = [S]
    pen = [np.full(S.shape[1], SHOOTER_PENALTY)]
    G = by_group(Z if Z is not None else np.zeros((len(s), 0)), s.group.to_numpy())
    blocks.append(G)
    pen.append(np.full(G.shape[1], FIELD_PENALTY))
    X = sparse.hstack(blocks).tocsr()
    pen = np.concatenate(pen)
    out = np.zeros(len(s))
    for k in range(5):
        off = nested_offset(s, base, k)
        tr, te = (s.fold != k).to_numpy(), (s.fold == k).to_numpy()
        w = fit_logistic(X[tr], y[tr], off[tr], pen)
        out[te] = logloss(y[te], off[te] + X[te] @ w)
    return out


def cross_season_losses(train_s, train_base_oof, test_s, test_base, Ztr, Zte) -> np.ndarray:
    """Field coefficients fitted on the training season (with its own shooter terms); on the test season the field
    term is fixed and only the shooter terms are fitted, on the other four folds of games."""
    ytr = train_s.made.to_numpy().astype(float)
    Str, _ = shooter_matrix(train_s)
    Gtr = by_group(Ztr if Ztr is not None else np.zeros((len(train_s), 0)), train_s.group.to_numpy())
    X = sparse.hstack([Str, Gtr]).tocsr()
    pen = np.concatenate([np.full(Str.shape[1], SHOOTER_PENALTY), np.full(Gtr.shape[1], FIELD_PENALTY)])
    w = fit_logistic(X, ytr, train_base_oof, pen)
    wf = w[Str.shape[1]:]
    Gte = by_group(Zte if Zte is not None else np.zeros((len(test_s), 0)), test_s.group.to_numpy())
    field = test_base + Gte @ wf
    y = test_s.made.to_numpy().astype(float)
    Ste, _ = shooter_matrix(test_s)
    out = np.zeros(len(test_s))
    for k in range(5):
        tr, te = (test_s.fold != k).to_numpy(), (test_s.fold == k).to_numpy()
        ws = fit_logistic(Ste[tr], y[tr], field[tr], np.full(Ste.shape[1], SHOOTER_PENALTY))
        out[te] = logloss(y[te], field[te] + Ste[te] @ ws)
    return out


def shooter_only_losses(test_s, test_base) -> np.ndarray:
    """A make model fitted on another season (its logit `test_base` for every test shot), plus a ridge shooter term
    fitted on the other four folds of games of the test season."""
    y = test_s.made.to_numpy().astype(float)
    S, _ = shooter_matrix(test_s)
    G = by_group(np.zeros((len(test_s), 0)), test_s.group.to_numpy())
    X = sparse.hstack([S, G]).tocsr()
    pen = np.concatenate([np.full(S.shape[1], SHOOTER_PENALTY), np.full(G.shape[1], FIELD_PENALTY)])
    out = np.zeros(len(test_s))
    for k in range(5):
        tr, te = (test_s.fold != k).to_numpy(), (test_s.fold == k).to_numpy()
        w = fit_logistic(X[tr], y[tr], test_base[tr], pen)
        out[te] = logloss(y[te], test_base[te] + X[te] @ w)
    return out


def clustered_se(x, games):
    g = pd.Series(np.asarray(x)).groupby(np.asarray(games)).sum()
    return float(np.sqrt(len(g)) * g.std() / len(x))


# ---------------------------------------------------------------- encodings of the true fields
def onehot(idx, K):
    Z = np.zeros((len(idx), K))
    Z[np.arange(len(idx)), np.asarray(idx, int)] = 1
    return Z


def binned(x, edges):
    return onehot(np.searchsorted(edges, x, side="right"), len(edges) + 1)


def true_encoding(s: pd.DataFrame, field: str) -> np.ndarray:
    """Fine bins of the true value (the field's full information as a make-model input)."""
    if field == "range":
        return binned(s.def_dist.to_numpy(), [1, 2, 3, 4, 5, 6, 8, 10, 15])
    if field == "dribbles":
        return binned(s.dribbles.to_numpy(), [0.5, 1.5, 2.5, 3.5, 4.5, 6.5, 9.5, 14.5])
    if field == "touch":
        return binned(np.maximum(s.touch_time.to_numpy(), 0), [0.5, 1, 1.5, 2, 3, 4, 6, 9, 13])
    if field == "clock":
        c = s.shot_clock.to_numpy()
        Z = binned(np.nan_to_num(c, nan=-1), [0, 2, 4, 7, 10, 13, 15, 18, 20, 22])
        Z[:, 0] = np.isnan(c)
        return Z
    if field == "general":
        return onehot(s.c_general.to_numpy(), 4)
    raise KeyError(field)


def range_encoding(s, field):
    return onehot(s[f"c_{field}"].to_numpy(), len(FIELDS[field]))
