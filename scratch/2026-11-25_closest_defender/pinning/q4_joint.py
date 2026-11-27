"""Question 4: both sides together.  Each shot gets a joint table over (closest defender, distance band); the prior is
the defender prior of question 3 times a band model that also reads that defender (his height and position against
the shooter's), and iterative proportional fitting matches the shooter's served counts (band margins per shooter,
game and shot value) and the defenders' served counts (defender margins per category) at once.  A: attempts only.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/q4_joint.py

writes q4_scores.csv; adds J_<band> columns to band_probs.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import BANDS, lgb_params, load_shots, score, served_dates, split  # noqa: E402
from q2_bands import group_counts, served_counts  # noqa: E402
from q3_defender import CATS, CF, D, candidate_frame, fit_membership, fit_prior, prior_probs, served_dict  # noqa: E402


def fit_band_given_defender(train, bio):
    import lightgbm as lgb
    cf = candidate_frame(train, bio)
    slot = np.argmax(train[D].to_numpy() == train.def_id.to_numpy()[:, None], axis=1)
    rows = cf.iloc[np.arange(len(train)) * 5 + slot]
    d = lgb.Dataset(rows[CF], train.band.to_numpy(), categorical_feature=["spot_i", "ctx_i"])
    return lgb.train(lgb_params(), d, num_boost_round=300)


def joint_ipf(J0, shooter_groups, sv_counts, members, N, cands, iters=40):
    """J0: n x 5 x 4.  shooter_groups: list of (row indices, band counts).  members/N/cands as in q3."""
    J = J0.copy()
    players = np.unique(cands)
    idx = {p: (cands == p) for p in players}
    for _ in range(iters):
        for rows, counts in shooter_groups:
            e = J[rows].sum(axis=(0, 1))
            f = np.clip((counts + 1e-3) / (e + 1e-3), 1e-3, 1e3)
            J[rows] *= f[None, None, :]
        J = np.maximum(J, 1e-12)
        J /= J.sum(axis=(1, 2), keepdims=True)
        X = J.sum(2)
        for cat, m in members.items():
            for p, mask in idx.items():
                target = N.get((p, cat), 0.0)
                e = float((X * mask * m[:, None]).sum())
                if e <= 0:
                    continue
                f = np.clip((target + 1e-3) / (e + 1e-3), 1e-3, 1e3)
                J = np.where(mask[:, :, None], J * (f ** m)[:, None, None], J)
            J = np.maximum(J, 1e-12)
            J /= J.sum(axis=(1, 2), keepdims=True)
            X = J.sum(2)
    return J


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    s = load_shots()
    bio = pd.read_parquet(HERE / "bio.parquet").drop_duplicates("player").set_index("player")
    dates = served_dates()
    train, _ = split(s, dates)
    train = train[train.valid & (train[D].to_numpy() == train.def_id.to_numpy()[:, None]).any(1)]
    day = s[s.date.isin(dates)].reset_index(drop=True)
    X0 = prior_probs(fit_prior(train, bio), day, bio)
    bm = fit_band_given_defender(train, bio)
    cf = candidate_frame(day, bio)
    Pb = bm.predict(cf[CF]).reshape(len(day), 5, 4)
    J0 = X0[:, :, None] * Pb
    mem = fit_membership(train)(day)
    served = served_dict(dates)
    w = served_counts(dates)
    cands = day[D].to_numpy()
    J = np.zeros_like(J0)
    for (date, game), idx in day.groupby(["date", "game_id"]).indices.items():
        g = day.iloc[idx]
        groups = []
        for (shooter, value), rows in g.groupby(["shooter", "value"]).indices.items():
            c = group_counts(w, date, shooter, value).astype(float)
            if c.sum() > 0:
                groups.append((rows, c / c.sum() * len(rows)))
        members = {}
        for c in CATS:
            if c == "overall":
                members[c] = np.ones(len(idx))
            elif c == "three":
                members[c] = (g.value.to_numpy() == 3).astype(float)
            elif c == "two":
                members[c] = (g.value.to_numpy() == 2).astype(float)
            else:
                members[c] = mem[c][idx]
        N = {(p, c): a for (p, c), (a, mk) in served.get(date, {}).items()}
        J[idx] = joint_ipf(J0[idx], groups, None, members, N, cands[idx])
    # shooter side only and defender side only, through the same joint machinery
    lg = day.in_log.to_numpy()
    slot = np.argmax(cands == day.def_id.fillna(-1).to_numpy()[:, None], axis=1)
    on = (cands == day.def_id.fillna(-1).to_numpy()[:, None]).any(1) & lg & day.valid.to_numpy()
    band = day.band.to_numpy()
    bp = pd.read_parquet(HERE / "band_probs.parquet")
    bp = day[["game_id", "action_number"]].merge(bp, on=["game_id", "action_number"], how="left")
    dp = pd.read_parquet(HERE / "def_probs.parquet")
    dp = day[["game_id", "action_number"]].merge(dp, on=["game_id", "action_number"], how="left")
    rows = []
    QA = bp[[f"A_{b}" for b in BANDS]].to_numpy()
    Qj = J.sum(1)
    for name, Q in [("band: play-by-play model alone", bp[[f"pbp_{b}" for b in BANDS]].to_numpy()),
                    ("band: joint prior alone (defender-aware band model)", J0.sum(1)),
                    ("band: shooter side alone, exact (question 2, A)", QA),
                    ("band: both sides together, A", Qj)]:
        rows.append(dict(method=name, **score(Q[lg, band[lg]], Q[lg].argmax(1) == band[lg])))
    XA = dp[[f"A_{k}" for k in range(5)]].to_numpy()
    for name, X in [("defender: prior alone", X0), ("defender: defender side alone (question 3, A)", XA),
                    ("defender: both sides together, A", J.sum(2))]:
        rows.append(dict(method=name, **score(X[on, slot[on]], X[on].argmax(1) == slot[on])))
    # the pair: true defender and true band together
    both = on & lg
    pj = J[both, slot[both], band[both]]
    pind = XA[both, slot[both]] * QA[both, band[both]]
    rows.append(dict(method="pair (defender and band): both sides together, A", **score(pj, np.zeros(both.sum()))))
    rows.append(dict(method="pair: the two separate answers multiplied", **score(pind, np.zeros(both.sum()))))
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))
    res.to_csv(HERE / "q4_scores.csv", index=False)
    full = pd.read_parquet(HERE / "band_probs.parquet")
    jdf = day[["game_id", "action_number"]].copy()
    for i, b in enumerate(BANDS):
        jdf[f"J_{b}"] = Qj[:, i]
    full = full.drop(columns=[c for c in full.columns if c.startswith("J_")]).merge(
        jdf, on=["game_id", "action_number"], how="left")
    full.to_parquet(HERE / "band_probs.parquet", index=False)


if __name__ == "__main__":
    main()
