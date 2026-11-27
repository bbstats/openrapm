"""Shared pieces: the scored dates, the training games, the true band, the play-by-play features, and the exact
count-conditioned placement.

Scored shots: logged attempts in the games of the dates whose served counts were pulled.  Training shots: logged
attempts in every other game of the log.  No model that scores a shot was fitted on a shot of its game or date.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
BANDS = ["b0_2", "b2_4", "b4_6", "b6p"]
EDGES = [2.0, 4.0, 6.0]
SPOTS = ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]
CONTEXTS = ["putback", "second_chance", "transition", "early", "s7_14", "s14_20", "s20_plus"]
POS = {"G": 1.0, "G-F": 1.5, "F-G": 1.5, "F": 2.0, "F-C": 2.5, "C-F": 2.5, "C": 3.0}


def band_index(dist):
    return np.searchsorted(EDGES, np.asarray(dist, dtype=float), side="right")


def served_dates() -> list[str]:
    sh = pd.read_parquet(HERE / "served_shooter_2015.parquet")
    de = pd.read_parquet(HERE / "served_defender_2015.parquet")
    sh = sh[~sh.kind.str.contains("_q")]
    de = de[~de.cat.str.contains("_q")]
    a = sh.groupby("date").kind.nunique()
    b = de.groupby("date").cat.nunique()
    return sorted(set(a[a == 5].index) & set(b[b == 6].index))


def load_shots() -> pd.DataFrame:
    s = pd.read_parquet(HERE / "shots_2015.parquet")
    bio = pd.read_parquet(HERE / "bio.parquet").drop_duplicates("player").set_index("player")
    s["spot_i"] = s.spot.map({k: i for i, k in enumerate(SPOTS)}).fillna(-1).astype(int)
    s["ctx_i"] = s.context.map({k: i for i, k in enumerate(CONTEXTS)}).fillna(-1).astype(int)
    s["ax"] = s.x.abs()
    s["sh_height"] = s.shooter.map(bio.height)
    s["sh_pos"] = s.shooter.map(bio.position.map(POS))
    s["band"] = np.where(s.in_log, band_index(s.def_dist.fillna(0)), -1)
    s["three"] = (s.value == 3).astype(int)
    return s


def split(s: pd.DataFrame, dates: list[str]):
    test_games = set(s.loc[s.date.isin(dates), "game_id"])
    train = s[s.in_log & ~s.game_id.isin(test_games) & ~s.date.isin(dates)]
    return train, test_games


PBP_FEATURES = ["spot_i", "ctx_i", "shot_dist", "ax", "y", "three", "period", "clock_s"]


def lgb_params(objective="multiclass", num_class=4):
    p = dict(objective=objective, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=3, verbose=-1)
    if objective == "multiclass":
        p["num_class"] = num_class
    return p


def shift(F: np.ndarray, b: int) -> np.ndarray:
    """F moved one step up along axis b (a shot added to band b), the overflow dropped."""
    G = np.zeros_like(F)
    src = [slice(None)] * F.ndim
    dst = [slice(None)] * F.ndim
    src[b] = slice(0, F.shape[b] - 1)
    dst[b] = slice(1, F.shape[b])
    G[tuple(dst)] = F[tuple(src)]
    return G


def exact_marginals(P: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Each shot's chance of each band when the n shots must fill `counts` exactly, every placement weighted by the
    product of the shots' own chances P (n x K).  Exact, by forward and backward sums over count vectors."""
    n, K = P.shape
    counts = np.asarray(counts, dtype=int)
    assert counts.sum() == n
    shape = tuple(counts + 1)
    fwd = [np.zeros(shape)]
    fwd[0][(0,) * K] = 1.0
    for i in range(n):
        F = sum(shift(fwd[-1], b) * P[i, b] for b in range(K))
        F /= F.sum()
        fwd.append(F)
    bwd = [None] * (n + 1)
    R = np.zeros(shape)
    R[(0,) * K] = 1.0
    bwd[n] = R
    for i in range(n - 1, -1, -1):
        R = sum(shift(bwd[i + 1], b) * P[i, b] for b in range(K))
        R /= R.sum()
        bwd[i] = R
    out = np.zeros((n, K))
    for i in range(n):
        F, R = fwd[i], bwd[i + 1]
        Rflip = R[tuple(slice(None, None, -1) for _ in range(K))]   # R[counts - c]
        for b in range(K):
            if counts[b] == 0:
                continue
            # sum over c of F[c] * R[counts - e_b - c]: R flipped and moved down one along b
            Rb = np.zeros(shape)
            src = [slice(None)] * K
            dst = [slice(None)] * K
            src[b] = slice(1, shape[b])
            dst[b] = slice(0, shape[b] - 1)
            Rb[tuple(dst)] = Rflip[tuple(src)]
            out[i, b] = P[i, b] * float((F * Rb).sum())
    tot = out.sum(1, keepdims=True)
    return out / np.where(tot > 0, tot, 1)


def soft_marginals(P: np.ndarray, counts: np.ndarray, iters: int = 200) -> np.ndarray:
    """When the counts do not add up to the shots: weights per band so that expected counts match the counts scaled
    to the number of shots (iterative proportional fitting)."""
    n = len(P)
    target = np.asarray(counts, float)
    target = target / max(target.sum(), 1e-9) * n
    w = np.ones(P.shape[1])
    for _ in range(iters):
        Q = P * w
        Q /= Q.sum(1, keepdims=True)
        e = Q.sum(0)
        w *= np.where(e > 0, (target + 1e-9) / (e + 1e-9), 1)
    Q = P * w
    return Q / Q.sum(1, keepdims=True)


def score(p_true: np.ndarray, top1: np.ndarray) -> dict:
    p = np.clip(p_true, 1e-6, 1)
    return dict(shots=len(p), chance_of_truth=float(np.mean(p_true)), top1=float(np.mean(top1)),
                log_loss=float(-np.mean(np.log(p))))
