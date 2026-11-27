"""Question 3: each shot's closest defender from the defenders' served counts.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/q3_defender.py

Prior: a model of which of the five defenders on the floor is the closest (heights, positions, the shooter's height
and position, the shot's location and how the possession reached it), fitted on the log's other games.  Then, per
game, iterative proportional fitting over the game's shots so that every defender's expected counts match his
served counts: overall, threes, twos, tracking's shot distance under 6 ft, under 10 ft, over 15 ft (A, attempts
only), and also the makes in each (B, known after the result).  Membership in the shot-distance categories is a
chance from a model of tracking's shot distance given the play-by-play's.  The blocker and the fouler (known after
the result) are added as a prior that gives them their training rate of being the closest defender.

writes q3_scores.csv, q3_by_spot.csv, def_probs.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import PBP_FEATURES, POS, lgb_params, load_shots, score, served_dates, split  # noqa: E402

D = ["d1", "d2", "d3", "d4", "d5"]
O = ["o1", "o2", "o3", "o4", "o5"]
CATS = ["overall", "three", "two", "lt6", "lt10", "gt15"]


def candidate_frame(s, bio):
    """One row per shot and defender on the floor."""
    h = bio.height
    p = bio.position.map(POS)
    wt = bio.weight
    dh = np.column_stack([s[c].map(h).to_numpy(dtype=float) for c in D])
    dp = np.column_stack([s[c].map(p).to_numpy(dtype=float) for c in D])
    dw = np.column_stack([s[c].map(wt).to_numpy(dtype=float) for c in D])
    oh = np.column_stack([s[c].map(h).to_numpy(dtype=float) for c in O])
    sh_h = s.shooter.map(h).to_numpy(dtype=float)
    sh_rank = (oh < sh_h[:, None]).sum(1) + 0.5 * ((oh == sh_h[:, None]).sum(1) - 1)
    d_rank = np.argsort(np.argsort(np.nan_to_num(dh, nan=78) + np.arange(5) * 1e-3, axis=1), axis=1)
    rows = {}
    n = len(s)
    rows["shot"] = np.repeat(np.arange(n), 5)
    rows["slot"] = np.tile(np.arange(5), n)
    for f in PBP_FEATURES:
        rows[f] = np.repeat(s[f].to_numpy(), 5)
    rows["c_height"] = dh.ravel()
    rows["c_pos"] = dp.ravel()
    rows["c_weight"] = dw.ravel()
    rows["c_rank"] = d_rank.ravel()
    rows["sh_height"] = np.repeat(sh_h, 5)
    rows["sh_pos"] = np.repeat(s.shooter.map(p).to_numpy(dtype=float), 5)
    rows["h_diff"] = rows["c_height"] - rows["sh_height"]
    rows["mirror"] = np.abs(rows["c_rank"] - np.repeat(sh_rank, 5))
    rows["c_rel_h"] = (dh - np.nanmean(dh, 1, keepdims=True)).ravel()
    return pd.DataFrame(rows)


CF = PBP_FEATURES + ["c_height", "c_pos", "c_weight", "c_rank", "sh_height", "sh_pos", "h_diff", "mirror", "c_rel_h"]


def fit_prior(train, bio):
    import lightgbm as lgb
    cf = candidate_frame(train, bio)
    truth = (train[D].to_numpy() == train.def_id.to_numpy()[:, None]).ravel().astype(int)
    p = lgb_params("binary")
    d = lgb.Dataset(cf[CF], truth, categorical_feature=["spot_i", "ctx_i"])
    return lgb.train(p, d, num_boost_round=300)


def prior_probs(model, s, bio):
    cf = candidate_frame(s, bio)
    q = model.predict(cf[CF]).reshape(-1, 5)
    return q / q.sum(1, keepdims=True)


def fit_membership(train):
    """Chances that tracking's shot distance is under 6, under 10, over 15 ft, from the play-by-play's shot."""
    import lightgbm as lgb
    feats = ["spot_i", "shot_dist", "ax", "y", "three"]
    models = {}
    for name, lab in [("lt6", train.log_dist < 6), ("lt10", train.log_dist < 10), ("gt15", train.log_dist > 15)]:
        d = lgb.Dataset(train[feats], lab.astype(int), categorical_feature=["spot_i"])
        models[name] = lgb.train(lgb_params("binary"), d, num_boost_round=200)
    return lambda s: {k: m.predict(s[feats]) for k, m in models.items()}


def ipf_game(X0, members, N, cands, iters=60):
    """X0: n x 5 prior; members: dict cat -> n weights in [0, 1]; N: dict (player, cat) -> served count;
    cands: n x 5 player ids.  Returns n x 5 chances whose per-defender expected counts match N."""
    X = X0.copy()
    players = np.unique(cands)
    idx = {p: (cands == p) for p in players}
    for _ in range(iters):
        for cat, m in members.items():
            for p, mask in idx.items():
                target = N.get((p, cat), 0.0)
                e = float((X * mask * m[:, None]).sum())
                if e <= 0:
                    continue
                f = np.clip((target + 1e-3) / (e + 1e-3), 1e-3, 1e3)
                X = np.where(mask, X * f ** m[:, None], X)
            X = np.maximum(X, 1e-9)
            X /= X.sum(1, keepdims=True)
    return X


def run_ipf(day, X0, mem, served, mode):
    out = np.zeros_like(X0)
    cands = day[D].to_numpy()
    made = day.made.to_numpy().astype(float)
    for (date, game), idx in day.groupby(["date", "game_id"]).indices.items():
        sv = served.get(date, {})
        members = {}
        for c in CATS:
            if c == "overall":
                m = np.ones(len(idx))
            elif c == "three":
                m = (day.value.to_numpy()[idx] == 3).astype(float)
            elif c == "two":
                m = (day.value.to_numpy()[idx] == 2).astype(float)
            else:
                m = mem[c][idx]
            if mode == "A":
                members[c] = m
            else:
                members[c + "_m"] = m * made[idx]
                members[c + "_x"] = m * (1 - made[idx])
        N = {}
        for (p, c), (a, mk) in sv.items():
            if mode == "A":
                N[(p, c)] = a
            else:
                N[(p, c + "_m")] = mk
                N[(p, c + "_x")] = a - mk
        out[idx] = ipf_game(X0[idx], members, N, cands[idx])
    return out


def served_dict(dates, shuffle_rng=None):
    de = pd.read_parquet(HERE / "served_defender_2015.parquet")
    de = de[de.date.isin(dates) & de.cat.isin(CATS)]
    if shuffle_rng is not None:
        # placebo: each defender gets his own counts from another of the pulled dates (his habits kept, the game lost)
        parts = []
        for p, g in de.groupby("player"):
            ds = g.date.unique()
            if len(ds) < 2:
                parts.append(g.assign(date="none"))
                continue
            perm = dict(zip(ds, np.roll(shuffle_rng.permutation(ds), 1)))
            parts.append(g.assign(date=g.date.map(perm)))
        de = pd.concat(parts)
    out = {}
    for r in de.itertuples():
        out.setdefault(r.date, {})[(r.player, r.cat)] = (float(r.dfga), float(r.dfgm))
    return out


def with_block_foul(day, X0, rates):
    X = X0.copy()
    cands = day[D].to_numpy()
    for col, r in [("blocker_id", rates["block"]), ("fouler_id", rates["foul"])]:
        who = day[col].to_numpy()
        m = who > 0
        hit = cands == who[:, None]
        rows = m & hit.any(1)
        Xr = X[rows]
        h = hit[rows]
        other = Xr * ~h
        other = other / np.maximum(other.sum(1, keepdims=True), 1e-12) * (1 - r)
        X[rows] = np.where(h, r, other)
    return X


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    s = load_shots()
    bio = pd.read_parquet(HERE / "bio.parquet").drop_duplicates("player").set_index("player")
    dates = served_dates()
    train, _ = split(s, dates)
    train = train[train.valid & (train[D].to_numpy() == train.def_id.to_numpy()[:, None]).any(1)]
    day = s[s.date.isin(dates)].reset_index(drop=True)
    print(f"dates {len(dates)}, games {day.game_id.nunique()}, FGA {len(day)}; training shots {len(train)}")
    model = fit_prior(train, bio)
    X0 = prior_probs(model, day, bio)
    mem = fit_membership(train)(day)
    rates = {"block": float((train.loc[train.blocker_id > 0, "blocker_id"] ==
                             train.loc[train.blocker_id > 0, "def_id"]).mean()),
             "foul": float((train.loc[train.fouler_id > 0, "fouler_id"] ==
                            train.loc[train.fouler_id > 0, "def_id"]).mean())}
    print("training rate the blocker / the fouler is the closest defender:", rates)
    served = served_dict(dates)

    truth_slot = np.argmax(day[D].to_numpy() == day.def_id.fillna(-1).to_numpy()[:, None], axis=1)
    scored = (day.in_log & day.valid & (day[D].to_numpy() == day.def_id.fillna(-1).to_numpy()[:, None]).any(1)) \
        .to_numpy()
    print(f"scored shots {scored.sum()}")
    results, P = [], {}

    def add(name, X):
        P[name] = X
        pt = X[scored, truth_slot[scored]]
        top = X[scored].argmax(1) == truth_slot[scored]
        results.append(dict(method=name, **score(pt, top)))

    add("blind: one in five", np.full_like(X0, 0.2))
    add("prior alone (heights, positions, location)", X0)
    XA = run_ipf(day, X0, mem, served, "A")
    add("A attempts only: prior fitted to the served counts", XA)
    XB = run_ipf(day, X0, mem, served, "B")
    add("B with makes (after the result): prior fitted to the served counts", XB)
    Xbf = with_block_foul(day, X0, rates)
    add("prior + blocker and fouler (after the result)", Xbf)
    add("A + blocker and fouler (after the result)", run_ipf(day, Xbf, mem, served, "A"))
    add("B + blocker and fouler (after the result)", run_ipf(day, Xbf, mem, served, "B"))
    # tempered: a small share of the prior mixed back in, for counts that disagree with the log
    for eps in (0.02, 0.05, 0.1):
        add(f"A mixed with {eps:.0%} prior", (1 - eps) * XA + eps * X0)
    # the share of prior mixed back in chosen on the OTHER dates (leave one date out), from a grid
    grid = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    XT = np.zeros_like(XA)
    chosen = []
    dcol = day.date.to_numpy()
    for dd in dates:
        here = dcol == dd
        other = scored & ~here
        lls = [-np.mean(np.log(np.clip(((1 - e) * XA + e * X0)[other, truth_slot[other]], 1e-6, 1))) for e in grid]
        e = grid[int(np.argmin(lls))]
        chosen.append(e)
        XT[here] = (1 - e) * XA[here] + e * X0[here]
    print("prior share chosen on the other dates:", sorted(set(chosen)))
    add("A tempered: prior share chosen on the other dates", XT)
    # only overall counts (the cheapest pull)
    served_ov = {d: {k: v for k, v in sv.items() if k[1] == "overall"} for d, sv in served.items()}
    add("A with the Overall category only", run_ipf(day, X0, mem, served_ov, "A"))
    served_23 = {d: {k: v for k, v in sv.items() if k[1] in ("overall", "three")} for d, sv in served.items()}
    add("A with Overall and 3 Pointers only", run_ipf(day, X0, mem, served_23, "A"))
    for keep, label in [(("overall", "three", "lt6"), "Overall, 3 Pointers, under 6 ft"),
                        (("overall", "three", "lt6", "gt15"), "Overall, 3 Pointers, under 6 ft, over 15 ft")]:
        sub_ = {d: {k: v for k, v in sv.items() if k[1] in keep} for d, sv in served.items()}
        add(f"A with {label} only", run_ipf(day, X0, mem, sub_, "A"))
    # placebo
    sp = served_dict(dates, np.random.default_rng(3))
    add("PLACEBO A: each defender's counts from another date", run_ipf(day, X0, mem, sp, "A"))
    res = pd.DataFrame(results)
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))
    res.to_csv(HERE / "q3_scores.csv", index=False)

    by = []
    sub = day[scored]
    for sp_, g in sub.groupby("spot"):
        i = g.index.to_numpy()
        for name in ["prior alone (heights, positions, location)", "A attempts only: prior fitted to the served counts",
                     "B with makes (after the result): prior fitted to the served counts",
                     "A + blocker and fouler (after the result)"]:
            X = P[name]
            by.append(dict(spot=sp_, method=name.split(":")[0], shots=len(i),
                           chance_of_truth=X[i, truth_slot[i]].mean(), top1=(X[i].argmax(1) == truth_slot[i]).mean()))
    for nm, mask in [("blocked", sub.blocker_id > 0), ("made with a shooting foul", sub.fouler_id > 0)]:
        i = sub[mask].index.to_numpy()
        for name in ["prior alone (heights, positions, location)", "A attempts only: prior fitted to the served counts",
                     "A + blocker and fouler (after the result)"]:
            X = P[name]
            by.append(dict(spot=nm, method=name.split(":")[0], shots=len(i),
                           chance_of_truth=X[i, truth_slot[i]].mean(), top1=(X[i].argmax(1) == truth_slot[i]).mean()))
    by = pd.DataFrame(by)
    print(by.pivot_table(index="spot", columns="method", values=["top1"]).round(3).to_string())
    print(by.pivot_table(index="spot", columns="method", values=["chance_of_truth"]).round(3).to_string())
    by.to_csv(HERE / "q3_by_spot.csv", index=False)
    out = day[["game_id", "action_number", "date"]].copy()
    out["truth_slot"] = np.where(scored, truth_slot, -1)
    for name, key in [("prior alone (heights, positions, location)", "prior"),
                      ("A attempts only: prior fitted to the served counts", "A"),
                      ("B with makes (after the result): prior fitted to the served counts", "B")]:
        for k in range(5):
            out[f"{key}_{k}"] = P[name][:, k]
    out.to_parquet(HERE / "def_probs.parquet", index=False)


if __name__ == "__main__":
    main()
