"""Question 2: each shot's defender-distance band from the shooter's served counts.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/q2_bands.py

Per shooter-game the served counts fix how many of his twos and threes fall in each band (A: attempts only, known
before the result), and with the makes by band, how many of his made and missed twos and threes (B: known after the
result).  Placements: every consistent placement equally likely; or weighted by a play-by-play model of the band,
conditioned exactly on the counts.  Scored on logged shots of the pulled dates; models fitted on the other games.

writes q2_scores.csv, q2_by_spot.csv, q2_leak.csv, band_probs.parquet (per shot, every shot of the pulled dates)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (BANDS, PBP_FEATURES, exact_marginals, lgb_params, load_shots, score, served_dates,  # noqa: E402
                    soft_marginals, split)


def fit_band_model(train, features, rounds=300):
    import lightgbm as lgb
    d = lgb.Dataset(train[features], train.band, categorical_feature=["spot_i", "ctx_i"])
    return lgb.train(lgb_params(), d, num_boost_round=rounds)


def shooter_habits(train, s):
    """The shooter's band shares in the training games, pulled toward the league's by value with 20 shots."""
    out = np.zeros((len(s), 4))
    for v in (2, 3):
        t = train[train.value == v]
        league = np.bincount(t.band, minlength=4) / len(t)
        c = t.groupby(["shooter", "band"]).size().unstack(fill_value=0).reindex(columns=range(4), fill_value=0)
        sh = (c.values + 20 * league) / (c.values.sum(1, keepdims=True) + 20)
        sh = pd.DataFrame(sh, index=c.index)
        m = (s.value == v).to_numpy()
        out[m] = sh.reindex(s.shooter[m]).fillna(pd.Series(league)).to_numpy()
        missing = ~s.shooter[m].isin(c.index).to_numpy()
        out[np.where(m)[0][missing]] = league
    return out


def served_counts(dates):
    sh = pd.read_parquet(HERE / "served_shooter_2015.parquet")
    sh = sh[sh.date.isin(dates) & sh.kind.isin(BANDS)]
    w = sh.pivot_table(index=["date", "player"], columns="kind", values=["FG2A", "FG2M", "FG3A", "FG3M"],
                       fill_value=0)
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    return w.reindex(columns=[f"{k}_{b}" for k in ["FG2A", "FG2M", "FG3A", "FG3M"] for b in BANDS], fill_value=0)


def group_counts(w, date, shooter, value, made=None):
    k = "FG2" if value == 2 else "FG3"
    if (date, shooter) not in w.index:
        return np.zeros(4, int)
    r = w.loc[(date, shooter)]
    a = np.array([r[f"{k}A_{b}"] for b in BANDS], int)
    m = np.array([r[f"{k}M_{b}"] for b in BANDS], int)
    if made is None:
        return a
    return m if made == 1 else a - m


def place(day, P, w, mode):
    """Band chances for every shot of `day` (rows aligned with P), conditioned on the counts in w."""
    out = P.copy()
    stats = dict(exact=0, soft=0, nocount=0)
    keys = ["date", "shooter", "value"] + (["made"] if mode == "B" else [])
    for key, idx in day.groupby(keys).indices.items():
        counts = group_counts(w, *key) if mode == "B" else group_counts(w, *key)
        if counts.sum() == 0:
            stats["nocount"] += len(idx)
            continue
        if counts.sum() == len(idx):
            out[idx] = exact_marginals(P[idx], counts)
            stats["exact"] += len(idx)
        else:
            out[idx] = soft_marginals(P[idx], counts)
            stats["soft"] += len(idx)
    return out, stats


def forced_mask(day, w, mode):
    keys = ["date", "shooter", "value"] + (["made"] if mode == "B" else [])
    f = np.zeros(len(day), bool)
    for key, idx in day.groupby(keys).indices.items():
        c = group_counts(w, *key)
        if c.sum() == len(idx) and (c > 0).sum() == 1:
            f[idx] = True
    return f


def log_counts(day):
    """The counts the log itself gives, for shooter-games fully in the log (a ceiling: counts that agree with truth)."""
    cov = day.groupby(["date", "shooter"]).in_log.agg(["sum", "size"])
    full = cov[cov["sum"] == cov["size"]].index
    d = day.set_index(["date", "shooter"])
    d = d[d.index.isin(full)].reset_index()
    rows = {}
    for (date, shooter), g in d.groupby(["date", "shooter"]):
        r = {}
        for v, k in [(2, "FG2"), (3, "FG3")]:
            gv = g[g.value == v]
            for i, b in enumerate(BANDS):
                r[f"{k}A_{b}"] = int((gv.band == i).sum())
                r[f"{k}M_{b}"] = int(((gv.band == i) & (gv.made == 1)).sum())
        rows[(date, shooter)] = r
    w = pd.DataFrame.from_dict(rows, orient="index")
    w.index = pd.MultiIndex.from_tuples(w.index, names=["date", "player"])
    return w, full


def shuffled_counts(day, w, rng):
    """Placebo: each shooter-game takes the served counts of another shooter-game on another date with the same
    number of twos, threes, made twos and made threes, so the counts stay feasible but belong to someone else."""
    g = day.groupby(["date", "shooter"]).agg(n2=("value", lambda v: (v == 2).sum()),
                                             n3=("value", lambda v: (v == 3).sum()),
                                             m2=("made", lambda m: 0), m3=("made", lambda m: 0))
    t = day.assign(m2=(day.value == 2) & (day.made == 1), m3=(day.value == 3) & (day.made == 1))
    g["m2"] = t.groupby(["date", "shooter"]).m2.sum()
    g["m3"] = t.groupby(["date", "shooter"]).m3.sum()
    g = g[g.index.isin(w.index)]
    out = w.copy()
    moved = 0
    for _, grp in g.groupby(["n2", "n3", "m2", "m3"]):
        keys = list(grp.index)
        if len(keys) < 2:
            continue
        perm = list(rng.permutation(len(keys)))
        for a, b in zip(keys, [keys[p] for p in perm]):
            out.loc[a] = w.loc[b].values
            moved += a != b
    return out, moved


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    s = load_shots()
    dates = served_dates()
    train, test_games = split(s, dates)
    day = s[s.date.isin(dates)].reset_index(drop=True)
    print(f"dates {len(dates)}, games {day.game_id.nunique()}, FGA {len(day)}, logged {day.in_log.sum()}; "
          f"training logged shots {len(train)} in {train.game_id.nunique()} games")
    w = served_counts(dates)

    m_pbp = fit_band_model(train, PBP_FEATURES)
    P_pbp = m_pbp.predict(day[PBP_FEATURES])
    hab_tr = shooter_habits(train, train)   # in-sample habits for fitting are a leak of the band; use leave-game-out
    # leave-one-game-out habits for the training rows, so the model learns how much a habit is worth out of sample
    hab_tr = np.zeros((len(train), 4))
    games = train.game_id.unique()
    folds = np.array_split(np.random.default_rng(1).permutation(games), 5)
    for f in folds:
        m = train.game_id.isin(f).to_numpy()
        hab_tr[m] = shooter_habits(train[~m], train[m])
    tr2 = train.copy()
    for i in range(4):
        tr2[f"hab{i}"] = hab_tr[:, i]
    hab_day = shooter_habits(train, day)
    day2 = day.copy()
    for i in range(4):
        day2[f"hab{i}"] = hab_day[:, i]
    F2 = PBP_FEATURES + [f"hab{i}" for i in range(4)]
    m_hab = fit_band_model(tr2, F2)
    P_hab = m_hab.predict(day2[F2])
    base = np.zeros((len(day), 4))
    for v in (2, 3):
        base[(day.value == v).to_numpy()] = np.bincount(train[train.value == v].band, minlength=4) / \
            (train.value == v).sum()
    U = np.full((len(day), 4), 0.25)

    lg = day.in_log.to_numpy()
    truth = day.band.to_numpy()
    rows = []
    probs = {}

    def add(name, Q, mask=lg):
        probs[name] = Q
        pt = Q[mask, truth[mask]]
        top = Q[mask].argmax(1) == truth[mask]
        r = dict(method=name, **score(pt, top))
        rows.append(r)
        return r

    add("blind base rates by shot value", base)
    add("play-by-play model alone", P_pbp)
    add("play-by-play + shooter's habits from other games", P_hab)
    for mode in ("A", "B"):
        label = "A attempts only" if mode == "A" else "B with makes (after the result)"
        Q, st = place(day, U, w, mode)
        add(f"{label}: every consistent placement equally likely", Q)
        Q, st = place(day, P_pbp, w, mode)
        print(mode, "placement:", st)
        add(f"{label}: play-by-play model conditioned on the counts", Q)
        Q, _ = place(day, P_hab, w, mode)
        add(f"{label}: play-by-play + habits conditioned on the counts", Q)
        f = forced_mask(day, w, mode)
        rows.append(dict(method=f"{label}: share of logged shots whose band is forced outright",
                         shots=int(lg.sum()), chance_of_truth=float(f[lg].mean())))
        fm = f & lg
        Qf, _ = place(day, P_pbp, w, mode)
        rows.append(dict(method=f"{label}: on the forced shots, served band = log band",
                         shots=int(fm.sum()), chance_of_truth=float((Qf[fm].argmax(1) == truth[fm]).mean())))
    # ceiling: counts from the log itself, on shooter-games fully in the log
    wl, full = log_counts(day)
    fullmask = day.set_index(["date", "shooter"]).index.isin(full)
    for mode in ("A", "B"):
        label = "A attempts only" if mode == "A" else "B with makes (after the result)"
        Q, _ = place(day, P_pbp, w, mode)
        add(f"[full shooter-games] {label}: served counts", Q, fullmask & lg)
        Q, _ = place(day, P_pbp, wl, mode)
        add(f"[full shooter-games] {label}: the log's own counts (if served agreed with the log)", Q, fullmask & lg)
    add("[full shooter-games] play-by-play model alone", P_pbp, fullmask & lg)
    # placebo
    rng = np.random.default_rng(7)
    ws, moved = shuffled_counts(day, w, rng)
    print(f"placebo: {moved} shooter-games took another's counts")
    for mode in ("A", "B"):
        label = "A attempts only" if mode == "A" else "B with makes (after the result)"
        Q, _ = place(day, P_pbp, ws, mode)
        add(f"PLACEBO counts shuffled across games: {label}", Q)
        if mode == "A":
            QPl = Q

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))
    res.to_csv(HERE / "q2_scores.csv", index=False)

    # by spot
    QA, _ = place(day, P_pbp, w, "A")
    QB, _ = place(day, P_pbp, w, "B")
    probs["A"], probs["B"] = QA, QB

    # noise correction: the served band is not always the log's band.  On shots whose served band is forced, the
    # table of served band against log band, from the OTHER dates (leave one date out), by shot value; each shot's
    # chances are then mapped through it.
    fA = forced_mask(day, w, "A") & lg
    served_b = QA.argmax(1)
    QAc = np.zeros_like(QA)
    for dd in dates:
        here = (day.date == dd).to_numpy()
        for v in (2, 3):
            src = fA & ~here & (day.value == v).to_numpy()
            C = np.ones((4, 4))
            np.add.at(C, (served_b[src], truth[src]), 1)
            C /= C.sum(1, keepdims=True)
            m = here & (day.value == v).to_numpy()
            QAc[m] = QA[m] @ C
    probs["Acal"] = QAc
    pt = QAc[lg, truth[lg]]
    extra = pd.DataFrame([dict(method="A attempts only: conditioned on the counts, then noise-corrected "
                                      "(served-vs-log table from forced shots of other dates)",
                               **score(pt, QAc[lg].argmax(1) == truth[lg]))])
    print(extra.round(4).to_string(index=False))
    res = pd.concat([res, extra], ignore_index=True)
    res.to_csv(HERE / "q2_scores.csv", index=False)
    by = []
    for sp, g in day[lg].groupby("spot"):
        i = g.index.to_numpy()
        for name, Q in [("base", base), ("pbp", P_pbp), ("A", QA), ("B", QB)]:
            by.append(dict(spot=sp, method=name, shots=len(i), chance_of_truth=Q[i, truth[i]].mean(),
                           top1=(Q[i].argmax(1) == truth[i]).mean()))
    by = pd.DataFrame(by).pivot_table(index=["spot"], columns="method", values=["chance_of_truth", "top1"])
    by["shots"] = day[lg].groupby("spot").size()
    print(by.round(3).to_string())
    by.to_csv(HERE / "q2_by_spot.csv")

    # leak of the result in B: bin by the chance of 4+ ft; actual make rate vs what the true band implies
    import lightgbm as lgb
    fb = PBP_FEATURES + ["band"]
    mm = lgb.train(lgb_params("binary"), lgb.Dataset(train[fb], train.made, categorical_feature=["spot_i", "ctx_i"]),
                   400)
    implied = np.full(len(day), np.nan)
    implied[lg] = mm.predict(day.loc[lg, fb])
    leak = []
    for name, Q in [("A", QA), ("B", QB), ("pbp", P_pbp)]:
        p_open = Q[:, 2] + Q[:, 3]
        t = pd.DataFrame({"p_open": p_open[lg], "made": day.made[lg], "implied": implied[lg]})
        t["bin"] = pd.cut(t.p_open, [-0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.01])
        g = t.groupby("bin", observed=True).agg(shots=("made", "size"), make_rate=("made", "mean"),
                                                 true_band_implies=("implied", "mean"))
        g["method"] = name
        leak.append(g.reset_index())
    leak = pd.concat(leak)
    print(leak.round(3).to_string(index=False))
    # one number per method: logistic regression of the make on the true band's implied logit (an offset) and the
    # placement's chance of 4+ ft.  No leak: the coefficient is near 0.  A leak: makes are placed open, so positive.
    import statsmodels.api as sm
    # the offset: a make model fitted on the training games with the play-by-play inputs AND the true band, read at
    # each scored shot's true band, so the coefficient measures what the placement says about the make beyond both
    imp = np.clip(implied[lg], 1e-3, 1 - 1e-3)
    offl = np.log(imp / (1 - imp))
    for name, Q in [("A", QA), ("B", QB), ("pbp", P_pbp)]:
        p_open = (Q[:, 2] + Q[:, 3])[lg]
        X = sm.add_constant(p_open)
        m = sm.GLM(day.made[lg].to_numpy(), X, family=sm.families.Binomial(), offset=offl).fit()
        print(f"leak check {name}: coefficient on the placement's chance of 4+ ft beyond the true band "
              f"{m.params[1]:+.3f} (se {m.bse[1]:.3f})")
        leak = pd.concat([leak, pd.DataFrame([dict(method=name, bin="coefficient beyond true band",
                                                   make_rate=m.params[1], true_band_implies=m.bse[1])])])
    leak.to_csv(HERE / "q2_leak.csv", index=False)

    out = day[["game_id", "action_number", "date", "shooter", "value", "made", "spot", "in_log", "band"]].copy()
    for name, Q in [("pbp", P_pbp), ("A", QA), ("B", QB), ("hab", P_hab), ("base", base), ("Acal", QAc), ("PlA", QPl)]:
        for i, b in enumerate(BANDS):
            out[f"{name}_{b}"] = Q[:, i]
    out["forcedA"] = forced_mask(day, w, "A")
    out["forcedB"] = forced_mask(day, w, "B")
    out.to_parquet(HERE / "band_probs.parquet", index=False)


if __name__ == "__main__":
    main()
